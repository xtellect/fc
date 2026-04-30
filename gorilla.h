/*
 * Copyright (c) 2006-Present, Redis Ltd.
 * All rights reserved.
 *
 * Licensed under your choice of (a) the Redis Source Available License 2.0
 * (RSALv2); or (b) the Server Side Public License v1 (SSPLv1); or (c) the
 * GNU Affero General Public License v3 (AGPLv3).
 */


#ifndef GORILLA_H
#define GORILLA_H

#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>

typedef uint64_t timestamp_t;

typedef enum {
    CR_OK = 0,
    CR_ERR = 1,
    CR_END = 2,
} ChunkResult;

typedef struct Sample {
    timestamp_t timestamp;
    double value;
} Sample;

typedef union {
    double d;
    int64_t i;
    uint64_t u;
} union64bits;

#define CANONICAL_NAN_BITS 0x7ff8000000000000ULL

typedef struct CompressedChunk {
    uint64_t size; // in bytes
    uint64_t count;
    uint64_t idx; // bit index

    union64bits baseValue;
    uint64_t baseTimestamp;

    uint64_t *data;

    uint64_t prevTimestamp;
    int64_t prevTimestampDelta;

    union64bits prevValue;
    uint8_t prevLeading;
    uint8_t prevTrailing;
} CompressedChunk;

typedef struct Compressed_Iterator {
    CompressedChunk *chunk;
    uint64_t idx;
    uint64_t count;

    // timestamp vars
    uint64_t prevTS;
    int64_t prevDelta;

    // value vars
    union64bits prevValue;
    uint8_t leading;
    uint8_t trailing;
    uint8_t blocksize;
} Compressed_Iterator;

ChunkResult Compressed_Append(CompressedChunk *chunk, timestamp_t timestamp, double value);
ChunkResult Compressed_ChunkIteratorGetNext(void *iter, Sample *sample);

/* 
 * Compatibility wrappers for test_fc.c
 * n: number of doubles
 */
size_t gorilla_enc(const double* src, size_t n, uint8_t* out, size_t cap);
size_t gorilla_dec(const uint8_t* in, size_t in_bytes, double* dst, size_t dst_n);

#endif
