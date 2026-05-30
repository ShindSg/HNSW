CC     = gcc
CFLAGS = -std=c99 -Wall -Wextra -O2
TARGET = hnsw_program

$(TARGET): hnsw_impl.c hnsw.h
	$(CC) $(CFLAGS) hnsw_impl.c -o $(TARGET) -lm

.PHONY: clean
clean:
	rm -f $(TARGET)