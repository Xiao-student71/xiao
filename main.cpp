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
        cv::Mat rgb_img(1080,1440,CV_8UC3,(void*)rgb);
        cv::Mat img;
        cv::cvtColor(rgb_img, img, cv::COLOR_RGB2BGR);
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
    
    
    //2.不做高斯模糊：3*3模糊会把灯条的蓝色糊到相邻像素，
    //  反而让掩膜向数字3扩散，造成粘连；HSV分割本身已经很干净

    //3.颜色分割（关键改动）
    //灰度化后灯条≈140、数字3≈132，灰度阈值永远分不开两者；
    //灯条是蓝色，饱和度S≈150~220；数字3是灰白，S只有≈55~70
    cv::Mat hsv;
    cv::cvtColor(roi, hsv, cv::COLOR_BGR2HSV);
    std::vector<cv::Mat> hsv_ch;
    cv::split(hsv, hsv_ch);              // hsv_ch[0]=H [1]=S [2]=V
    cv::Mat mask_s, mask_v, binary;
    cv::threshold(hsv_ch[1], mask_s, 100, 255, cv::THRESH_BINARY);  // S>100：滤掉白色数字3（数字3的S只有55~70）
    cv::threshold(hsv_ch[2], mask_v, 150, 255, cv::THRESH_BINARY);  // V>150：只留灯条亮芯，滤掉光晕/暗背景
    cv::bitwise_and(mask_s, mask_v, binary);

    //4.形态学处理：只用 1*3 的竖条核做闭运算，补灯条的竖向断点；
    //  不用3*3/5*5：竖条只有2~5像素宽，会被腐蚀掉；横向膨胀会把灯条糊到数字3上
    cv::Mat k1 = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(1, 3));
    cv::morphologyEx(binary, binary, cv::MORPH_CLOSE, k1);

    //5.检索，用RETR_EXTERNAL
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(binary, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    //6.筛选：面积>15，且高/宽>4（灯条是竖长条，数字3是方胖块），此处由ai辅助生成
    std::vector<std::vector<cv::Point>> filtered_contours;
    for (const auto& contour : contours) {
        if(cv::contourArea(contour) < 20)continue;
        cv::RotatedRect rbox = cv::minAreaRect(contour);
        const float w=rbox.size.width,h=rbox.size.height;
        const float aspect = std::max(w,h)/std::min(w,h);
        if(aspect>8.0f||aspect<1.5f)continue;
        const double extent = cv::contourArea(contour) / (w * h);
        if(extent<0.5)continue;
        filtered_contours.push_back(contour);
    }
    
    //对图片进行imwrite看看效果
    cv::imwrite("/home/xiao/binary/binary_" + std::to_string(cnt++) + ".png", binary);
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