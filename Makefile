NVCC := nvcc
NVCC_FLAGS := -O3 -std=c++17
TARGET := bin/image_processor
SRC := src/image_processor.cu

all: $(TARGET)

$(TARGET): $(SRC)
	@mkdir -p bin
	$(NVCC) $(NVCC_FLAGS) $(SRC) -o $(TARGET)

clean:
	rm -rf bin output/*.pgm output/execution_log.txt

.PHONY: all clean
