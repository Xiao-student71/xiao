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
        cv::imwrite("/home/xiao/t_p/frame_" + std::to_string(cnt++) + ".png", img);
        std::cout << "saved " << cnt << std::endl;
        cv::waitKey(1);
    
    //图像解析部分，考虑后续使用双线程
    //1.ROI.范围暂为(0,0,1440,1080)，后续调整相关算法
    uint16_t x=0;
    uint16_t y=0;
    uint16_t w=1440;
    uint16_t h=1080;
    cv::Mat roi=img(cv::Rect(x,y,w,h));
    //2.去噪
    //灰度化
    cv::cvtColor(roi,roi,cv::COLOR_BGR2GRAY);
    //GaussianBlur，7*7核，成本稍低，用作实验
    cv::GaussianBlur(roi, roi, cv::Size(7, 7), 0);
    //边缘处理，采用补常数法，白边。注：此处指令由Copilot生成
    cv::copyMakeBorder(roi, roi, 7, 7, 3, 3, cv::BORDER_CONSTANT, cv::Scalar(255, 255, 255)); 
    //暂时忽略边缘梯度，直接进行二值化

    //3.二值化，手动阈值（图片背景分明单调，应试），100
    
    cv::Mat binary_a;
    cv::Mat binary_b;
    cv::Mat binary;
    //取亮色
    cv::threshold(roi, binary_a, 100, 255, cv::THRESH_BINARY);
    //去数字3，即去最亮色
    cv::threshold(roi, binary_b, 200, 255, cv::THRESH_BINARY_INV);
    //将两图像进行按位与操作，得到最终二值化图像
    cv::bitwise_and(binary_a, binary_b, binary);
    //对图片进行imwrite看看效果
    cv::imwrite("/home/xiao/binary/binary_" + std::to_string(cnt++) + ".png", roi);

    //控制指令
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