#include <iostream>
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
    

    short assist=10;
    //1.open
    //meta
    int fd_meta = open(META_PATH, O_RDWR);
    while(assist)
    {
        fd_meta=open(META_PATH, O_RDWR);
        if(fd_meta < 0) {
        perror("open meta failed");
        assist--;
        sleep(5);
        }
        else
        {
            printf("open meta success\n");
            assist=10;
            break;
        }
    }
    
    //image pool
    int fd_pool = open(POOL_PATH, O_RDWR);
    while(assist)
    {
        fd_pool=open(POOL_PATH, O_RDWR);
        if(fd_pool < 0) {
        perror("open image pool failed");
        assist--;
        sleep(5);
        }
        else
        {
            printf("open image pool success\n");
            assist=10;
            break;
        }
    }
    //2.mmap
    //meta
    ShmMetaRegion* meta = (ShmMetaRegion*)mmap(nullptr,264,PROT_READ | PROT_WRITE, MAP_SHARED, fd_meta, 0);
    if(meta == MAP_FAILED) {
        perror("mmap meta failed");
        return -1;
    }
    //image pool
    uint8_t* image_pool = (uint8_t*)mmap(nullptr,IMAGE_POOL_SIZE,PROT_READ | PROT_WRITE, MAP_SHARED, fd_pool, 0);
    if(image_pool == MAP_FAILED) {
        perror("mmap image pool failed");
        return -1;
    }
    std::cout<<"meta->header.magic: "<<meta->header.magic<<std::endl;
    std::cout<<"meta->header.version: "<<meta->header.version<<std::endl;
    std::cout<<"meta->header.created_ns: "<<meta->header.created_ns<<std::endl;
    //3.read image
    //初始化
    uint8_t rd=meta->frame.read_idx;
    FrameMeta frame= meta->frame.slots[rd];
    const uint8_t* rgb=nullptr;
    //持续读取
    int cnt=0;
    while(true)
    {
        if(consume_frame(meta->frame,frame))
    {
        const uint8_t* rgb=image_pool+frame.buffer_id*IMAGE_SIZE;
        cv::Mat img(1080,1440,CV_8UC3,(void*)rgb);
        cv::imwrite("/home/xiao/frame_" + std::to_string(cnt++) + ".png", img);
        std::cout << "saved " << cnt << std::endl;
        cv::waitKey(1);
    
    ControlCmd cmd;
    cmd.frame_id=frame.frame_id;
    cmd.mode=1;
    cmd.target_yaw=0.0f;
    cmd.target_pitch=0.0f;

    publish_control(meta->control,cmd);
    }
    }
    return 0;
}