# fc - Floating-Point Compressor
# Copyright (c) 2026 Praveen Vaddadi <thynktank@gmail.com>
# Licensed under the Apache License, Version 2.0.
# See LICENSE and NOTICE for details.

CC ?= clang
CFLAGS ?= -O3 -mavx2 -msse4.2 -mbmi -mlzcnt -std=c11 -Wall -Wextra -Wpedantic -Wconversion -pthread
LDLIBS ?= -lm

HAVE_ZSTD := $(shell pkg-config --exists libzstd && echo 1)
ifeq ($(HAVE_ZSTD),1)
  CFLAGS += -DHAVE_ZSTD $(shell pkg-config --cflags libzstd)
  LDLIBS += $(shell pkg-config --libs libzstd)
endif

HAVE_LZ4 := $(shell pkg-config --exists liblz4 && echo 1)
ifeq ($(HAVE_LZ4),1)
  CFLAGS += -DHAVE_LZ4 $(shell pkg-config --cflags liblz4)
  LDLIBS += $(shell pkg-config --libs liblz4)
endif

HAVE_FPZIP := $(shell test -f /usr/include/fpzip.h && echo 1)
ifeq ($(HAVE_FPZIP),1)
  CFLAGS += -DHAVE_FPZIP
  LDLIBS += -lfpzip
endif

all: test_fc

fc.o: fc.c fc.h
	$(CC) $(CFLAGS) -c fc.c -o fc.o

gorilla.o: gorilla.c gorilla.h
	$(CC) $(CFLAGS) -c gorilla.c -o gorilla.o

test_fc: test_fc.c fc.o gorilla.o
	$(CC) $(CFLAGS) -o $@ test_fc.c fc.o gorilla.o $(LDLIBS)

test: test_fc
	./test_fc

clean:
	rm -f fc.o gorilla.o test_fc test_fc.csv

.PHONY: all test clean
