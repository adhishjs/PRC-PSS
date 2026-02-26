#include <opencv2/opencv.hpp>
#include <iostream>
#include <fstream>
#include <vector>
#include <thread>
#include <sys/socket.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <unistd.h>
#include <string.h>
#include <mutex>
#include <fcntl.h>
#include <atomic>
#include <termios.h>
#include <gpiod.h>
#include <algorithm>
#include <sched.h>
#include <pthread.h>
#include <cmath>
#include <chrono>
#include <deque>
#include <sys/stat.h>
#include <time.h>
#include <signal.h>
#include <errno.h>

extern "C" {
#include "postprocess.h"
#include "vbx_cnn_api.h"
}

// ================= CONFIG =================
#define PORT 8080
#define STREAM_QUALITY 30
#define CAM_WIDTH 320
#define CAM_HEIGHT 240
#define CAM_FPS 30
#define SERVER_FPS_LIMIT 30  

// GPIO / Servo
const char *GPIO_CHIP = "gpiochip0";
const int SERVO_X_LINE = 2;
const int SERVO_Y_LINE = 3;
const int LASER_LINE = 7;    // Laser GPIO  line 7
const int SERVO_MIN_US = 600;
const int SERVO_MAX_US = 2400;
const int PWM_PERIOD_US = 20000;

// Camera FOV (Logitech C270 typical)
const float HFOV_DEG = 58.0f;
const float VFOV_DEG = 50.0f;

// Servo neutral centers
const int PAN_CENTER  = 67; // calibrated with respet to camera and servo position
const int TILT_CENTER = 65; // calibrated with respet to camera and servo position

// Control / smoothing (tuned)
const float EMA_PAN_ALPHA  = 0.45f;   // pan smoothing (fast)
const float EMA_TILT_ALPHA = 0.20f;   // tilt smoothing (slower, more stable)

// PD control
const float PD_KP_PAN  = 0.52f;
const float PD_KD_PAN  = 0.1f;
const float PD_KP_TILT = 0.35f; 
const float PD_KD_TILT = 0.18f;  // increased D for damping tilt

const float DEADZONE_PAN  = 0.5f;  
const float DEADZONE_TILT = 0.6f;   

const float MAX_RATE_PAN  = 10.0f;   // deg per update
const float MAX_RATE_TILT = 9.0f;   // increased for faster tilt

// Target timeout expressed in chrono (400 ms)
const std::chrono::milliseconds TARGET_TIMEOUT_MS(400);

// angle-level low-pass
const float ANGLE_ALPHA_PAN = 0.25f;
const float ANGLE_ALPHA_TILT = 0.12f;

const float SCORE_THRESH = 0.10f; // confidence gating
const int MEDIAN_N = 3;
const float MIN_BOX_H = 10.0f; // ignore tiny boxes

const float DEG2RAD = 3.14159265358979323846f / 180.0f;
const float RAD2DEG = 180.0f / 3.14159265358979323846f;

// Single LED sysfs path 
const std::string LED_PATH = "/sys/class/leds/led1/brightness";

// ================= GLOBALS =================
cv::Mat sharedFrame;
long long sharedFrameId = 0;
std::mutex captureMtx;

struct TargetBox {
    float x,y,w,h;
    std::chrono::steady_clock::time_point last_seen_time;
    float score;
    TargetBox(): x(0), y(0), w(0), h(0),
                 last_seen_time(std::chrono::steady_clock::time_point::min()),
                 score(0.0f) {}
};
TargetBox globalTarget;

std::mutex targetMtx;
int globalPipeFd[2];

std::atomic<bool> keepRunning(true);
std::atomic<bool> cameraActive(false);

std::atomic<int> angleX(PAN_CENTER);
std::atomic<int> angleY(TILT_CENTER);

std::atomic<bool> fireTriggered(false);

// Laser state
std::atomic<bool> laserOn(false);

// Optional software Y offset (set via env FORCE_Y_OFFSET)
float SOFTWARE_Y_OFFSET = 0.0f;

// ================= HELPERS =================
inline float clampf(float v, float lo, float hi) { return std::max(lo, std::min(hi, v)); }

void pin_thread_to_core(int core_id) {
    cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(core_id, &cs);
    pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cs);
}
void set_realtime_priority() {
    struct sched_param sp; sp.sched_priority = 50;
    if (pthread_setschedparam(pthread_self(), SCHED_FIFO, &sp) != 0) {
        fprintf(stderr, "[RT] pthread_setschedparam failed (insufficient privileges?)\n");
    }
}

float median_of_deque(std::deque<float>& d) {
    if (d.empty()) return 0.0f;
    std::vector<float> v(d.begin(), d.end());
    std::sort(v.begin(), v.end());
    return v[v.size()/2];
}

// EMA filter
struct EMA {
    float alpha; float val; bool init;
    EMA(float a=0.4f): alpha(a), val(0), init(false) {}
    float update(float x) {
        if (!init) { val=x; init=true; return val; }
        val = alpha*x + (1.0f-alpha)*val; return val;
    }
    void reset(){ init=false; val=0; }
};

// PD controller
struct PD {
    float kp,kd,last_err;
    PD(float p=0.5f,float d=0.05f): kp(p), kd(d), last_err(0) {}
    float step(float target, float current, float dt) {
        float e = target - current;
        float d = (e - last_err) / (dt + 1e-6f);
        last_err = e;
        return kp*e + kd*d;
    }
    void reset(){ last_err = 0; }
};

// Simple Kalman 2D
struct SimpleKalman2D {
    float x,y,vx,vy,q,r; bool init;
    SimpleKalman2D(): x(0), y(0), vx(0), vy(0), q(0.02f), r(0.12f), init(false) {}
    void reset(){ init=false; vx=vy=0; }
    void update(float mx, float my, float dt) {
        if (!init) { x=mx; y=my; vx=0; vy=0; init=true; return; }
        x += vx*dt; y += vy*dt;
        float k = q/(q+r);
        float ex = mx - x; float ey = my - y;
        x += k*ex; y += k*ey;
        vx += (k*ex)/(dt + 1e-6f);
        vy += (k*ey)/(dt + 1e-6f);
    }
};

// LED helper
bool led_available() {
    return access(LED_PATH.c_str(), F_OK) == 0;
}

void flash_led() {
    std::thread([]{
        std::ofstream f(LED_PATH);
        if (!f.is_open()) {
            fprintf(stderr, "[LED] Failed to open %s: %s\n", LED_PATH.c_str(), strerror(errno));
            return;
        }
        f << "1\n"; f.flush();
        usleep(100000);
        f << "0\n"; f.flush();
    }).detach();
}

// ================= SERVO PWM (precise) =================
void run_servo_precise(int line_num, std::atomic<int>& angle_atomic) {
    pin_thread_to_core(3);
    set_realtime_priority();
    struct gpiod_chip *chip = gpiod_chip_open_by_name(GPIO_CHIP);
    if (!chip) return;
    struct gpiod_line *line = gpiod_chip_get_line(chip, line_num);
    if (!line) { gpiod_chip_close(chip); return; }
    gpiod_line_request_output(line, "servo_tracker", 0);
    struct timespec ts;
    while (keepRunning) {
        int a = angle_atomic.load();
        a = std::max(0, std::min(180, a));
        int on_us = SERVO_MIN_US + (a * (SERVO_MAX_US - SERVO_MIN_US) / 180);
        int off_us = PWM_PERIOD_US - on_us;
        gpiod_line_set_value(line, 1);
        ts.tv_sec = on_us / 1000000;
        ts.tv_nsec = (on_us % 1000000) * 1000;
        clock_nanosleep(CLOCK_MONOTONIC, 0, &ts, NULL);
        gpiod_line_set_value(line, 0);
        ts.tv_sec = off_us / 1000000;
        ts.tv_nsec = (off_us % 1000000) * 1000;
        clock_nanosleep(CLOCK_MONOTONIC, 0, &ts, NULL);
    }
    gpiod_line_release(line);
    gpiod_chip_close(chip);
}
void servoThreadX(){ run_servo_precise(SERVO_X_LINE, angleX); }
void servoThreadY(){ run_servo_precise(SERVO_Y_LINE, angleY); }

// ================= LASER THREAD =================
void laserThread() {
    pin_thread_to_core(3);
    set_realtime_priority();

    struct gpiod_chip *chip = gpiod_chip_open_by_name(GPIO_CHIP);
    if (!chip) {
        fprintf(stderr, "[LASER] ERROR: Unable to open %s\n", GPIO_CHIP);
        return;
    }

    struct gpiod_line *line = gpiod_chip_get_line(chip, LASER_LINE);
    if (!line) {
        fprintf(stderr, "[LASER] ERROR: Unable to get line %d\n", LASER_LINE);
        gpiod_chip_close(chip);
        return;
    }

    if (gpiod_line_request_output(line, "laser_driver", 0) < 0) {
        fprintf(stderr, "[LASER] ERROR: Failed requesting line %d as output\n", LASER_LINE);
        gpiod_chip_close(chip);
        return;
    }

    fprintf(stderr, "[LASER] Laser control thread active (line %d)\n", LASER_LINE);

    while (keepRunning) {
        int val = laserOn.load() ? 1 : 0;
        gpiod_line_set_value(line, val);
        // small sleep to avoid busy spin; keeps low latency
        usleep(2000);
    }

    // ensure laser off on exit
    gpiod_line_set_value(line, 0);
    gpiod_line_release(line);
    gpiod_chip_close(chip);
}

// ================= INPUT THREAD =================
void inputThread() {
    if (!isatty(STDIN_FILENO)) {
        // No interactive TTY — skip interactive input thread to avoid blocking or messing terminal
        fprintf(stderr, "[Input] STDIN not a TTY — input thread exiting\n");
        return;
    }

    struct termios oldt, newt;
    if (tcgetattr(STDIN_FILENO, &oldt) != 0) {
        fprintf(stderr, "[Input] tcgetattr failed\n");
        return;
    }
    newt = oldt; newt.c_lflag &= ~(ICANON | ECHO);
    tcsetattr(STDIN_FILENO, TCSANOW, &newt);
    while (keepRunning) {
        int c = getchar();
        if (c == '1') {
            fireTriggered = true;
            fprintf(stderr, "[Input] Fire key pressed\n");
        }
        if (c == 'q') {
            keepRunning = false;
            fprintf(stderr, "[Input] Quit key pressed\n");
        }
        usleep(2000);
    }
    tcsetattr(STDIN_FILENO, TCSANOW, &oldt);
}

// ================= PARSER THREAD =================
void parserThread(int model_w, int model_h) {
    char buf[4096]; std::string accum;
    fcntl(globalPipeFd[0], F_SETFL, O_NONBLOCK);
    while (keepRunning) {
        ssize_t n = read(globalPipeFd[0], buf, sizeof(buf)-1);
        if (n <= 0) { usleep(2000); continue; }
        buf[n] = '\0'; accum += buf;
        bool found=false;
        float best_rx=0,best_ry=0,best_rw=0,best_rh=0,best_score=0;
        float max_area=0;
        size_t pos;
        while ((pos = accum.find('\n')) != std::string::npos) {
            std::string line = accum.substr(0,pos);
            accum.erase(0,pos+1);
            size_t p = line.find("found at (x,y,w,h)");
            if (p != std::string::npos) {
                const char* data_ptr = line.c_str() + p + strlen("found at (x,y,w,h)");
                float x=0,y=0,w=0,h=0,score=1.0f;
                int cnt = sscanf(data_ptr, "%f %f %f %f %f", &x,&y,&w,&h,&score);
                if (cnt < 4) continue;
                float sx = (float)CAM_WIDTH / model_w;
                float sy = (float)CAM_HEIGHT / model_h;
                float rx = x * sx, ry = y * sy, rw = w * sx, rh = h * sy;
                float area = rw*rh;
                if (rh < MIN_BOX_H) continue;
                if (cnt>=5 && score < SCORE_THRESH) continue;
                if (area > max_area) { max_area = area; best_rx=rx; best_ry=ry; best_rw=rw; best_rh=rh; best_score=score; found=true; }
            }
        }
        if (found) {
            auto now = std::chrono::steady_clock::now();
            std::lock_guard<std::mutex> lk(targetMtx);
            globalTarget.x = best_rx; globalTarget.y = best_ry; globalTarget.w = best_rw; globalTarget.h = best_rh;
            globalTarget.last_seen_time = now;
            globalTarget.score = best_score;
        }
    }
}

// ================= CAPTURE THREAD =================
void captureThread() {
    cv::Mat tmp; int device_id = 0;
    while (keepRunning) {
        std::string dev = "/dev/video" + std::to_string(device_id);
        if (access(dev.c_str(), F_OK) == -1) { device_id = 1 - device_id; usleep(500000); continue; }
        cv::VideoCapture cap(device_id, cv::CAP_V4L2);
        if (!cap.isOpened()) { device_id = 1 - device_id; usleep(500000); continue; }
        cap.set(cv::CAP_PROP_FRAME_WIDTH, CAM_WIDTH); cap.set(cv::CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT);
        cap.set(cv::CAP_PROP_FPS, CAM_FPS); cap.set(cv::CAP_PROP_BUFFERSIZE, 1);
        cameraActive = true;
        fprintf(stderr, "[Capture] Camera opened on /dev/video%d\n", device_id);
        while (keepRunning) {
            if (!cap.read(tmp) || tmp.empty()) { usleep(5000); continue; }
            std::lock_guard<std::mutex> lk(captureMtx); sharedFrame = tmp.clone(); sharedFrameId++;
        }
        cameraActive = false; cap.release();
    }
}

// ================= SERVER THREAD (mapping + control + streaming) =================
void serverThread() {
    pin_thread_to_core(2);

    float HFOV = HFOV_DEG * DEG2RAD;
    float VFOV = VFOV_DEG * DEG2RAD;
    int cx = CAM_WIDTH/2, cy = CAM_HEIGHT/2;

    EMA emaPan(EMA_PAN_ALPHA), emaTilt(EMA_TILT_ALPHA);
    PD pdPan(PD_KP_PAN, PD_KD_PAN), pdTilt(PD_KP_TILT, PD_KD_TILT);
    SimpleKalman2D kf;

    int server_fd = socket(AF_INET, SOCK_STREAM, 0);
    if (server_fd < 0) return;
    int opt=1; setsockopt(server_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    sockaddr_in addr{}; addr.sin_family = AF_INET; addr.sin_addr.s_addr = INADDR_ANY; addr.sin_port = htons(PORT);
    if (bind(server_fd, (sockaddr*)&addr, sizeof(addr)) < 0) { close(server_fd); return; }
    listen(server_fd, 3);

    fprintf(stderr, "[Server] HTTP MJPEG server started on port %d. Press '1' to fire.\n", PORT);

    while (keepRunning) {
        sockaddr_in cli{}; socklen_t len = sizeof(cli);
        int client = accept(server_fd, (sockaddr*)&cli, &len);
        if (client < 0) continue;
        std::string hdr = "HTTP/1.1 200 OK\r\nContent-Type: multipart/x-mixed-replace; boundary=frame\r\n\r\n";
        send(client, hdr.c_str(), hdr.size(), 0);

        cv::Mat frame, disp; std::vector<uchar> enc;
        long long last_id = -1;
        float anim_x=0, anim_y=0, anim_w=0, anim_h=0; bool anim=false;
        int shot_anim = 0;
        bool prev_alive = false;
        float angle_target_pan = PAN_CENTER;
        float angle_target_tilt = TILT_CENTER;
        std::deque<float> hx, hy;

        auto last_update = std::chrono::steady_clock::now();

        while (keepRunning) {
            { std::lock_guard<std::mutex> lk(captureMtx); if (!sharedFrame.empty() && sharedFrameId > last_id) { frame = sharedFrame.clone(); last_id = sharedFrameId; } }
            if (frame.empty()) { usleep(2000); continue; }

            TargetBox t;
            { std::lock_guard<std::mutex> lk(targetMtx); t = globalTarget; }
            auto now_tp = std::chrono::steady_clock::now();
            bool alive = (t.last_seen_time != std::chrono::steady_clock::time_point::min()) &&
                         ((now_tp - t.last_seen_time) < TARGET_TIMEOUT_MS);

            disp = frame.clone();

            // Stable TARGET LOCKED at top-center (fixed position)
            if (alive) {
                cv::putText(
                    disp,
                    "TARGET LOCKED",
                    cv::Point(disp.cols/2 - 150, disp.rows - 30),
                    cv::FONT_HERSHEY_SIMPLEX,
                    1.0,
                    cv::Scalar(255, 0, 0),
                    2,
                    cv::LINE_AA
                );
            }

            // Laser control: ON when alive, OFF when not
            if (alive) {
                if (!laserOn.load()) {
                    laserOn.store(true);
                    fprintf(stderr, "[LASER] ON (target detected)\n");
                }
            } else {
                if (laserOn.load()) {
                    laserOn.store(false);
                    fprintf(stderr, "[LASER] OFF (target lost)\n");
                }
            }

            if (alive) {
                if (!anim) { anim_x=t.x; anim_y=t.y; anim_w=t.w; anim_h=t.h; anim=true; }
                anim_x += (t.x - anim_x) * 0.4f;
                anim_y += (t.y - anim_y) * 0.4f;
                anim_w += (t.w - anim_w) * 0.4f;
                anim_h += (t.h - anim_h) * 0.4f;

                cv::rectangle(disp, cv::Rect((int)anim_x,(int)anim_y,(int)anim_w,(int)anim_h), cv::Scalar(0,0,255),2);

                if (!prev_alive) {
                    fprintf(stderr, "[Target] Detected. box=(%.1f,%.1f,%.1f,%.1f) score=%.2f\n", t.x, t.y, t.w, t.h, t.score);
                    prev_alive = true;
                }

                // face center (pixels)
                float face_x = anim_x + anim_w*0.5f;
                float face_y = anim_y + anim_h*0.5f;

                // median filter
                hx.push_back(face_x); if ((int)hx.size() > MEDIAN_N) hx.pop_front();
                hy.push_back(face_y); if ((int)hy.size() > MEDIAN_N) hy.pop_front();
                float med_x = median_of_deque(hx);
                float med_y = median_of_deque(hy);

                // time and dt
                auto now = std::chrono::steady_clock::now();
                std::chrono::duration<float> dt_d = now - last_update;
                float dt = dt_d.count(); if (dt <= 0.0f) dt = 0.033f;
                last_update = now;

                // Kalman update
                kf.update(med_x, med_y, dt);

                float smooth_x = kf.x;
                float smooth_y = kf.y;

                // EMA additional
                smooth_x = emaPan.update(smooth_x);
                smooth_y = emaTilt.update(smooth_y);

                // pixel -> normalized [-1,1]
                float norm_x = (smooth_x - cx) / (float)cx;
                float norm_y = (smooth_y - cy) / (float)cy;

                // apply software offset if configured
                norm_y += SOFTWARE_Y_OFFSET;

                // normalized -> camera angle (deg)
                float theta_x_deg = norm_x * (HFOV * RAD2DEG / 2.0f);
                float theta_y_deg = norm_y * (VFOV * RAD2DEG / 2.0f);

                // map to servo angles (camera upright)
                float desired_pan_raw  = (float)PAN_CENTER - theta_x_deg;
                float desired_tilt_raw = (float)TILT_CENTER + theta_y_deg;

                desired_pan_raw  = clampf(desired_pan_raw, 0.0f, 180.0f);
                desired_tilt_raw = clampf(desired_tilt_raw, 0.0f, 180.0f);

                // angle-level LPF
                angle_target_pan  = ANGLE_ALPHA_PAN  * desired_pan_raw  + (1.0f - ANGLE_ALPHA_PAN)  * angle_target_pan;
                angle_target_tilt = ANGLE_ALPHA_TILT * desired_tilt_raw + (1.0f - ANGLE_ALPHA_TILT) * angle_target_tilt;

                // PD control
                int curr_pan = angleX.load();
                int curr_tilt = angleY.load();
                float delta_pan = pdPan.step(angle_target_pan, (float)curr_pan, dt);
                float delta_tilt = pdTilt.step(angle_target_tilt, (float)curr_tilt, dt);

                float next_pan_f  = (float)curr_pan + delta_pan;
                float next_tilt_f = (float)curr_tilt + delta_tilt;

                // deadzone
                if (fabs(next_pan_f - curr_pan) < DEADZONE_PAN) next_pan_f = curr_pan;
                if (fabs(next_tilt_f - curr_tilt) < DEADZONE_TILT) next_tilt_f = curr_tilt;

                // rate limit
                next_pan_f  = curr_pan + clampf(next_pan_f - curr_pan, -MAX_RATE_PAN,  MAX_RATE_PAN);
                next_tilt_f = curr_tilt + clampf(next_tilt_f - curr_tilt, -MAX_RATE_TILT, MAX_RATE_TILT);

                int new_pan = std::max(0, std::min(180, (int)round(next_pan_f)));
                int new_tilt = std::max(0, std::min(180, (int)round(next_tilt_f)));

                angleX.store(new_pan);
                angleY.store(new_tilt);

                // draw small center dot
                cv::circle(disp, cv::Point((int)smooth_x, (int)smooth_y), 3, cv::Scalar(0,255,0), -1);

            } else {
                if (prev_alive) {
                    fprintf(stderr, "[Target] Lost\n");
                    prev_alive = false;
                }
                // idle: reset filters and slowly return to center
                anim = false;
                hx.clear(); hy.clear();
                emaPan.reset(); emaTilt.reset();
                pdPan.reset(); pdTilt.reset();
                kf.reset();
                angle_target_pan = PAN_CENTER; angle_target_tilt = TILT_CENTER;
                int cp = angleX.load(); int ct = angleY.load();
                float np = cp + (PAN_CENTER - cp) * 0.10f;
                float nt = ct + (TILT_CENTER - ct) * 0.10f;
                angleX.store(std::max(0, std::min(180, (int)round(np))));
                angleY.store(std::max(0, std::min(180, (int)round(nt))));
            }

            // fire handling
            if (fireTriggered.load()) {
                fireTriggered.store(false);
                if (alive) {
                    flash_led();
                    shot_anim = 8;
                    fprintf(stderr, "[Action] Shot fired (LED flashed)\n");
                } else {
                    fprintf(stderr, "[Action] Shot attempted but no active target\n");
                }
            }

            // shot animation + crosshair
            if (shot_anim > 0) {
                cv::putText(
                    disp,
                    "SHOT FIRED!",
                    cv::Point(disp.cols/2 - 150, disp.rows/2 - 20),
                    cv::FONT_HERSHEY_SIMPLEX,
                    1.5,
                    cv::Scalar(0, 0, 255),
                    2,
                    cv::LINE_AA
                );
                if (anim) {
                    int cx_sh = (int)(anim_x + anim_w*0.5f);
                    int cy_sh = (int)(anim_y + anim_h*0.5f);
                    cv::circle(disp, cv::Point(cx_sh, cy_sh), 20, cv::Scalar(255,0,0), 2);
                    cv::line(disp, cv::Point(cx_sh-25, cy_sh), cv::Point(cx_sh+25, cy_sh), cv::Scalar(255,0,0), 2);
                    cv::line(disp, cv::Point(cx_sh, cy_sh-25), cv::Point(cx_sh, cy_sh+25), cv::Scalar(255,0,0), 2);
                }
                shot_anim--;
            }

            static auto tstart = std::chrono::steady_clock::now(); static int frames = 0; frames++;
            auto tn = std::chrono::steady_clock::now();
            std::chrono::duration<float> e = tn - tstart;
            static float fps = 0.0f;
            if (e.count() >= 1.0f) { fps = frames / e.count(); frames = 0; tstart = tn; }
            cv::putText(disp, "FPS: " + std::to_string((int)fps), cv::Point(8,24), cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0,255,0),2);

            // encode & send
            cv::imencode(".jpg", disp, enc, {cv::IMWRITE_JPEG_QUALITY, STREAM_QUALITY});
            std::string frame_header = "--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + std::to_string(enc.size()) + "\r\n\r\n";
            if (send(client, frame_header.c_str(), frame_header.size(), MSG_NOSIGNAL) <= 0) break;
            if (send(client, (const char*)enc.data(), enc.size(), MSG_NOSIGNAL) <= 0) break;
            if (send(client, "\r\n", 2, MSG_NOSIGNAL) <= 0) break;

            usleep((useconds_t)(1000000 / SERVER_FPS_LIMIT));
        }

        close(client);
    }

    close(server_fd);
}

// ================= MAIN =================
int main(int argc, char** argv) {
    // Ignore SIGPIPE so socket write to closed peer won't kill the process
    signal(SIGPIPE, SIG_IGN);

    pin_thread_to_core(0);

    // detect led availability
    if (led_available()) {
        fprintf(stderr, "[LED] LED found at %s\n", LED_PATH.c_str());
    } else {
        fprintf(stderr, "[LED] LED not found; LED flashes will be skipped or will log failures\n");
    }

    // read optional software Y offset from env
    const char* env = getenv("FORCE_Y_OFFSET");
    if (env) {
        float v = atof(env);
        SOFTWARE_Y_OFFSET = v;
        fprintf(stderr, "[Config] SOFTWARE_Y_OFFSET set to %.3f from env\n", SOFTWARE_Y_OFFSET);
    } else {
        SOFTWARE_Y_OFFSET = 0.0f;
    }

    if (pipe(globalPipeFd) == -1) { perror("pipe"); return 1; }
    if (dup2(globalPipeFd[1], STDOUT_FILENO) == -1) { perror("dup2"); return 1; }
    close(globalPipeFd[1]);

    if (argc < 3) { fprintf(stderr,"Usage: %s MODEL_FILE POSTPROC\n", argv[0]); return 1; }

    vbx_cnn_t *vbx = vbx_cnn_init(NULL);
    if (!vbx) { fprintf(stderr, "vbx_cnn_init failed\n"); return 1; }
    model_t *model = nullptr;
    {
        FILE *f = fopen(argv[1],"rb");
        if (!f) { fprintf(stderr,"Model open failed\n"); return 1; }
        fseek(f,0,SEEK_END); long len = ftell(f); rewind(f);
        model = (model_t*)malloc(len);
        if (!model) { fprintf(stderr, "malloc model failed\n"); fclose(f); return 1; }
        fread(model,1,len,f); fclose(f);
        int alloc = model_get_allocate_bytes(model);
        model = (model_t*)realloc(model, alloc);
        model_t *dma = (model_t*)vbx_allocate_dma_buffer(vbx, alloc, 0);
        if (!dma) { fprintf(stderr, "vbx_allocate_dma_buffer failed\n"); return 1; }
        memcpy(dma, model, model_get_data_bytes(model));
        free(model); model = dma;
    }

    int model_w=0, model_h=0;
    int n_in = model_get_num_inputs(model);
    vbx_cnn_io_ptr_t io_buffers[16];
    for (int i=0;i<n_in;i++) {
        int* shape = model_get_input_shape(model,i);
        int dims = model_get_input_dims(model,i);
        model_h = shape[dims-2]; model_w = shape[dims-1];
        size_t len = model_get_input_length(model,i);
        io_buffers[i] = (vbx_cnn_io_ptr_t)vbx_allocate_dma_buffer(vbx, len * sizeof(uint8_t), 1);
        if (!io_buffers[i]) { fprintf(stderr, "Failed to allocate io buffer %d\n", i); return 1; }
    }
    int n_out = model_get_num_outputs(model);
    std::vector<fix16_t*> pp_ptrs(n_out);
    for (int o=0;o<n_out;o++) {
        size_t len = model_get_output_length(model,o);
        int bytes = (model_get_output_datatype(model,o)==VBX_CNN_CALC_TYPE_INT8 ? 1 :
                     model_get_output_datatype(model,o)==VBX_CNN_CALC_TYPE_INT16 ? 2 : 4);
        io_buffers[n_in + o] = (vbx_cnn_io_ptr_t)vbx_allocate_dma_buffer(vbx, len * bytes, 1);
        if (!io_buffers[n_in + o]) { fprintf(stderr, "Failed to allocate output buffer %d\n", o); return 1; }
        pp_ptrs[o] = (fix16_t*)(uintptr_t)io_buffers[n_in + o];
    }

    // Threads (keep thread objects so we can join on shutdown)
    std::thread tCap([](){ pin_thread_to_core(1); captureThread(); });
    std::thread tSrv([](){ pin_thread_to_core(2); serverThread(); });
    std::thread tSX([](){ pin_thread_to_core(3); servoThreadX(); });
    std::thread tSY([](){ pin_thread_to_core(3); servoThreadY(); });
    std::thread tLaser([](){ pin_thread_to_core(3); laserThread(); });
    std::thread tParser([&](){ parserThread(model_w, model_h); });
    std::thread tInput([](){ inputThread(); });

    cv::Mat frame, resized, rgb; std::vector<cv::Mat> planes;
    long long last_id = -1;

    while (keepRunning) {
        {
            std::lock_guard<std::mutex> lk(captureMtx);
            if (sharedFrame.empty() || sharedFrameId <= last_id) {
                if (!cameraActive) usleep(50000); else usleep(2000);
                continue;
            }
            frame = sharedFrame.clone(); last_id = sharedFrameId;
        }

        cv::resize(frame, resized, cv::Size(model_w, model_h));
        cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);
        cv::split(rgb, planes);
        size_t plane = model_w * model_h;
        uint8_t* base = (uint8_t*)io_buffers[0];
        memcpy(base, planes[0].data, plane);
        memcpy(base + plane, planes[1].data, plane);
        memcpy(base + plane*2, planes[2].data, plane);

        vbx_cnn_model_start(vbx, model, io_buffers);
        while (vbx_cnn_model_poll(vbx) > 0) usleep(10);

        int fps=0;
        pprint_post_process(argv[1], argv[2], model, pp_ptrs.data(), 1, fps);
        fflush(stdout);
    }

    // Signal threads to stop, join them for clean exit
    keepRunning = false;

    if (tInput.joinable()) tInput.join();
    if (tParser.joinable()) tParser.join();
    if (tLaser.joinable()) tLaser.join();
    if (tSX.joinable()) tSX.join();
    if (tSY.joinable()) tSY.join();
    if (tSrv.joinable()) tSrv.join();
    if (tCap.joinable()) tCap.join();

    // Ensure laser off before exit
    laserOn.store(false);
    usleep(50000);

    return 0;
}
