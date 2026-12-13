/* Restricted decoder for the pinned Parquet binary pages only. No file paths,
 * network, allocation from input, or unselected record writes. The Parquet page
 * and selection mask are validated by small_pages.py. Refuse larger distances.
 * Based on the public Snappy block format (not framed snappy):
 * https://github.com/google/snappy/blob/main/format_description.txt
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#define READ() _getc_nolock(stdin)
#else
#define READ() getc_unlocked(stdin)
#endif

#define CHECK(t) do { if (!(t)) { fprintf(stderr, "Unexpected page at line %d\n", __LINE__); exit(2); } } while (0)
enum { WINDOW = 65536, MAX_ROW = 8 * 1024 * 1024 };
static uint8_t window[WINDOW], record[MAX_ROW + 4], inbuffer[65536];
static uint32_t left, expected, produced, position, size, row, nrows, skip;
static const char *mask;

static inline uint32_t take(void) {
    CHECK(left > 0);
    int v = READ();
    CHECK(v >= 0);
    --left;
    return (uint32_t)v;
}
static inline uint32_t little(uint32_t count) {
    uint32_t v = 0;
    CHECK(count >= 1 && count <= 4);
    for (uint32_t i = 0; i < count; ++i) v |= take() << (8*i);
    return v;
}
static inline void emit(uint8_t v) {
    CHECK(produced < expected);
    window[produced++ % WINDOW] = v;
    if (skip) {
        /* Only the pinned plain page with all 425 values defined has a prefix. */
        const uint8_t header[7] = {3,0,0,0,0xd2,6,1};
        CHECK(skip <= sizeof(header) && v == header[sizeof(header) - skip]);
        --skip;
        return;
    }
    CHECK(row < nrows);
    if (position < 4) {
        size |= (uint32_t)v << (8 * position);
        record[position] = v;
        ++position;
        if (position == 4) CHECK(size > 0 && size <= MAX_ROW);
        return;
    }
    if (mask[row] == '1') record[position] = v;
    ++position;
    if (position == size + 4) {
        if (mask[row] == '1') CHECK(fwrite(record, 1, position, stdout) == position);
        ++row;
        position = size = 0;
    }
}
int main(int argc, char **argv) {
    CHECK(argc == 5);
#ifdef _WIN32
    CHECK(_setmode(_fileno(stdin), _O_BINARY) != -1);
    CHECK(_setmode(_fileno(stdout), _O_BINARY) != -1);
#endif
    CHECK(setvbuf(stdin, (char *)inbuffer, _IOFBF, sizeof inbuffer) == 0);
    left = (uint32_t)strtoul(argv[1], NULL, 10);
    expected = (uint32_t)strtoul(argv[2], NULL, 10);
    skip = (uint32_t)strtoul(argv[3], NULL, 10);
    mask = argv[4];
    nrows = (uint32_t)strlen(mask);
    CHECK(left > 0 && expected > 0 && nrows > 0 && nrows <= 1000);
    CHECK(strspn(mask, "01") == nrows && (skip == 0 || skip == 7));
    uint32_t shift = 0;
    uint64_t declared = 0;
    for (;;) {
        CHECK(shift <= 28);
        uint32_t a = take();
        declared |= (uint64_t)(a & 127u) << shift;
        if (!(a & 128u)) break;
        shift += 7;
    }
    CHECK(declared == expected);
    while (left) {
        uint32_t t = take(), kind = t & 3u, code = t >> 2;
        if (kind == 0) {
            uint32_t count = 1 + (code < 60 ? code : little(code - 59));
            CHECK(count > 0 && count <= left && count <= expected-produced);
            while (count--) emit((uint8_t)take());
        } else {
            uint32_t count = kind == 1 ? 4 + (code & 7) : 1 + code;
            uint32_t offset = kind == 1 ? ((t & 224u) << 3) | take() : little(kind == 2 ? 2 : 4);
            CHECK(offset > 0 && offset <= WINDOW && offset <= produced && count <= expected-produced);
            while (count--) emit(window[(produced - offset) % WINDOW]);
        }
    }
    CHECK(produced == expected && row == nrows && position == 0 && skip == 0);
    CHECK(fflush(stdout) == 0);
    return 0;
}
