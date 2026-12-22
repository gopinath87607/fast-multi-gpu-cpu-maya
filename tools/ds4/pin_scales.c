#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <errno.h>

typedef struct {
    void *p;
    size_t len;
    long pages;
    unsigned char *vec;
} PinMap;

int main(int argc, char **argv) {
    const char *root = argc > 1 ? argv[1] : "/mnt/nvme/DeepSeek-V4.1-Flash-1214-2.9bpw";
    char tpath[1024];
    snprintf(tpath, sizeof tpath, "%s/maya-ds4/tensors.txt", root);
    FILE *f = fopen(tpath, "r");
    if (!f) { perror(tpath); return 1; }
    char names[128][256]; memset(names, 0, sizeof names);
    long long offs[8] = {0}, lens[8] = {0}; int files[8] = {0}; int n = 0;
    char line[2048];
    while (fgets(line, sizeof line, f)) {
        int idx; char nm[256];
        if (sscanf(line, "file %d %255s", &idx, nm) == 2 && idx >= 0 && idx < 128)
            strncpy(names[idx], nm, 255);
        if (strstr(line, ".engram.embed.scale") && n < 8) {
            char name[256], dtype[64];
            if (sscanf(line, "t %255s %63s", name, dtype) >= 2) {
                char *p = strstr(line, dtype);
                if (p) {
                    p += strlen(dtype);
                    unsigned long long off, bytes; int file;
                    if (sscanf(p, "%d %llu %llu", &file, &off, &bytes) == 3) {
                        files[n] = file; offs[n] = (long long)off; lens[n] = (long long)bytes;
                        printf("pin_scales: %s file=%d off=%llu bytes=%llu\n", name, file, off, bytes);
                        n++;
                    }
                }
            }
        }
    }
    fclose(f);
    const long page = sysconf(_SC_PAGESIZE);
    PinMap maps[8]; int nm = 0;
    for (int i = 0; i < n; ++i) {
        char path[1024];
        snprintf(path, sizeof path, "%s/%s", root, names[files[i]]);
        int fd = open(path, O_RDONLY);
        if (fd < 0) { perror(path); return 1; }
        long long begin = offs[i] / page * page;
        size_t len = (size_t)(offs[i] - begin + lens[i]);
        void *p = mmap(NULL, len, PROT_READ, MAP_SHARED, fd, begin);
        close(fd);
        if (p == MAP_FAILED) { perror("mmap"); return 1; }
        volatile unsigned char sum = 0;
        unsigned char *b = (unsigned char *)p;
        for (size_t o = 0; o < len; o += (size_t)page) sum += b[o];
        int rc = mlock(p, len);
        printf("pin_scales: %s locked=%s %.2f GB sum=%u\n", path, rc ? strerror(errno) : "yes", (double)len/1e9, (unsigned)sum);
        fflush(stdout);
        long pages = (long)((len + (size_t)page - 1) / (size_t)page);
        maps[nm].p = p; maps[nm].len = len; maps[nm].pages = pages;
        maps[nm].vec = calloc((size_t)pages, 1);
        if (!maps[nm].vec) { perror("calloc"); return 1; }
        nm++;
    }
    printf("pin_scales: done, sleeping\n"); fflush(stdout);
    volatile unsigned char sink = 0;
    for (;;) {
        sleep(5);
        for (int i = 0; i < nm; ++i) {
            if (mincore(maps[i].p, maps[i].len, maps[i].vec) != 0) {
                perror("mincore");
                continue;
            }
            long miss = 0;
            unsigned char *b = (unsigned char *)maps[i].p;
            for (long pg = 0; pg < maps[i].pages; ++pg)
                if (!(maps[i].vec[pg] & 1)) { sink += b[(size_t)pg * (size_t)page]; miss++; }
            if (miss) {
                int rc = mlock(maps[i].p, maps[i].len);
                printf("pin_scales: restored %ld pages on map %d, mlock=%s\n",
                       miss, i, rc ? strerror(errno) : "yes");
                fflush(stdout);
            }
        }
    }
}
