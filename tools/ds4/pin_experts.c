#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <pthread.h>
#include <glob.h>
#include <errno.h>
typedef struct { volatile unsigned char *p; size_t len; int tid, nth; unsigned long sum; } Job;
static void *touch(void *arg){ Job *j=arg; size_t pg=4096; for(size_t off=(size_t)j->tid*pg; off<j->len; off+=(size_t)j->nth*pg) j->sum += j->p[off]; return NULL; }
int main(int argc,char**argv){
 const char *dir = argc>1?argv[1]:"/mnt/nvme/DeepSeek-V4.1-Flash-1214-2.9bpw/maya-ds4";
 int nth = argc>2?atoi(argv[2]):8;
 char pat[1024]; snprintf(pat,sizeof pat,"%s/model-*-of-00041.safetensors",dir);
 glob_t g; if(glob(pat,0,NULL,&g)!=0){perror("glob");return 1;}
 printf("pin: %zu files, %d threads\n",g.gl_pathc,nth); fflush(stdout);
 for(size_t i=0;i<g.gl_pathc;i++){
  const char *path=g.gl_pathv[i]; int fd=open(path,O_RDONLY); if(fd<0){perror(path);continue;}
  struct stat st; fstat(fd,&st); size_t len=(size_t)st.st_size;
  void *p=mmap(NULL,len,PROT_READ,MAP_SHARED,fd,0); if(p==MAP_FAILED){perror("mmap");close(fd);continue;}
  pthread_t th[64]; Job jobs[64];
  for(int t=0;t<nth;t++){jobs[t].p=(volatile unsigned char*)p;jobs[t].len=len;jobs[t].tid=t;jobs[t].nth=nth;jobs[t].sum=0;pthread_create(&th[t],NULL,touch,&jobs[t]);}
  unsigned long sum=0; for(int t=0;t<nth;t++){pthread_join(th[t],NULL);sum+=jobs[t].sum;}
  int rc=mlock(p,len); if(rc!=0) fprintf(stderr,"mlock %s: %s\n",path,strerror(errno));
  printf("pin: %zu/%zu %s %.2f GB %s (sum %lu)\n",i+1,g.gl_pathc,strrchr(path,'/')+1,(double)len/1e9,rc?"FAILED":"locked",sum); fflush(stdout);
  close(fd);
 }
 printf("pin: all locked, sleeping\n"); fflush(stdout);
 for(;;) pause();
}
