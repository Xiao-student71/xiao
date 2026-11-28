#include "shm_contract.h"

#include <cstdio>
#include <cstddef>
#include <cstring>
#include <unistd.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <opencv2/opencv.hpp>

static const char* META_PATH = "/tmp/autoaim_contingency_contract_meta";
static const char* POOL_PATH = "/tmp/autoaim_contingency_contract_image_pool";

int main() 
{
    //1.open
    //meta
    int fd_meta = open(META_PATH, O_RDWR);
    if(fd_meta < 0) {
        perror("open meta failed");
        return -1;
    }
    //image pool
    int fd_pool = open(POOL_PATH, O_RDWR);
    if(fd_pool < 0) {
        perror("open image pool failed");
        return -1;
    }
    //2.mmap
    //meta
    ShmMetaRegion* meta = (ShmMetaRegion*)mmap(nullptr, sizeof(ShmMetaRegion), PROT_READ | PROT_WRITE, MAP_SHARED, fd_meta, 0);
    if(meta == MAP_FAILED) {
        perror("mmap meta failed");
        return -1;
    }
    //image pool
    uint8_t* image_pool = (uint8_t*)mmap(nullptr, IMAGE_POOL_SIZE, PROT_READ | PROT_WRITE, MAP_SHARED, fd_pool, 0);
    if(image_pool == MAP_FAILED) {
        perror("mmap image pool failed");
        return -1;
    }
    std::cout<<"meta->header.magic: "<<meta->header.magic<<std::endl;
    std::cout<<"meta->header.version: "<<meta->header.version<<std::endl;
    std::cout<<"meta->header.created_ns: "<<meta->header.created_ns<<std::endl;
    std::cout<<"frame_id: "<<meta->frame.slots[0].frame_id<<std::endl;
    return 0;
}