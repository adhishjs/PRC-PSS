# =========================
# On-target Makefile (JPEG + OpenCV + Overlay + GPIO)
# =========================

# Compilers
CC  ?= riscv64-oe-linux-gcc
CXX ?= riscv64-oe-linux-g++

# Config
USE_JPEG ?= 1
kit = icicle

# Board Flags
ifeq ($(kit),icicle)
  C_FLAGS += -DUSE_INTERRUPTS=0 -DMSS_DDR -DDMA_DEV=\"udmabuf-ddr-nc0\"
else
  C_FLAGS += -DUSE_INTERRUPTS=1
endif

# --- Sources ---
C_SRCS = \
  pdma_helpers.c \
  fix16.c \
  fix16_exp.c \
  fix16_sqrt.c \
  fix16_str.c \
  fix16_trig.c \
  fract32.c \
  uint32.c \
  postprocess.c \
  postprocess_scrfd.c \
  postprocess_ssd.c \
  postprocess_retinaface.c \
  postprocess_license_plate.c \
  postprocess_pose.c \
  vbx_cnn_api.c \
  vbx_cnn_model.c

ifeq ($(USE_JPEG),1)
  C_SRCS += image.c
endif

CXX_SRCS = face_streamer.cpp

# --- VPATH ---
VPATH = pdma \
        ../postprocess/libfixmath \
        ../postprocess \
        ../../drivers/vectorblox

# --- Objects ---
C_OBJS   = $(addprefix obj/, $(notdir $(C_SRCS:.c=.o)))
CXX_OBJS = $(addprefix obj/, $(notdir $(CXX_SRCS:.cpp=.o)))

# --- Flags ---
OPENCV_CFLAGS = $(shell pkg-config --cflags opencv4)
OPENCV_LIBS   = -lopencv_core -lopencv_videoio -lopencv_imgcodecs -lopencv_imgproc

C_FLAGS += -Wall -O3 -MD \
           -I../../drivers/vectorblox/ \
           -I../../drivers/vectorblox/include \
           -I../postprocess/libfixmath/ \
           -Ipdma/ \
           -I../postprocess/ \
           $(OPENCV_CFLAGS)

# Linker flags (ADDED -lgpiod HERE)
LDFLAGS  += -L/usr/lib -L/usr/lib64 -L/usr/local/lib
LDLIBS   += -lpthread -lgpiod $(OPENCV_LIBS)

ifeq ($(USE_JPEG),1)
  LDLIBS   += -ljpeg
endif

# --- Targets ---
.PHONY: all clean overlay

all: face_streamer

obj/%.o: %.c
	@mkdir -p $(dir $@)
	$(CC) $(C_FLAGS) -c $< -o $@

obj/%.o: %.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(C_FLAGS) -c $< -o $@

face_streamer: $(CXX_OBJS) $(C_OBJS)
	$(CXX) $(LDFLAGS) -o $@ $^ $(LDLIBS)

overlay:
	cd dts && dtc -@ -O dtb -o mpfs_vbx.dtbo mpfs_vbx.dtso -Wno-reg_format -Wno-avoid_default_addr_size && \
	bash overlay.sh mpfs_vbx.dtbo
	
clean:
	rm -rf face_streamer obj
