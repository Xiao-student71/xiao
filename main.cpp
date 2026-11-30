#include <iostream>
#include "shm_contract.h"
#include <cstdio>
#include <cstddef>
#include <cstring>
#include <cmath>
#include <unistd.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <Eigen/Geometry>
#include <opencv2/opencv.hpp>
#define v_shoot 20.0
#define shoot_ys 50
struct pnp
{
    double u;
    double v;
    double fx1;
    double fx2;
    double fy;
    double W;
    double Z;
    uint16_t w_px;
    uint16_t w_py;
};//貌似测评软件用不到小孔成像？
//注：写这里的时候对fx的理解有误，后面将pnp_armour.fx认作像素单位的距离，fx认作焦距

static const char* META_PATH = "/tmp/autoaim_contingency_contract_meta";
static const char* POOL_PATH = "/tmp/autoaim_contingency_contract_image_pool";

int main() 
{
    
    bool shoot=0;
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
    //--------------------------------------------------------------------------------------------------------------------------------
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
    //----------------------------------------------------------------------------------------------------------------------------------
    //初始化
    uint8_t rd=meta->frame.read_idx;
    FrameMeta frame= meta->frame.slots[rd];
    const uint8_t* rgb=nullptr;
    //持续读取
    int cnt=0;
    //预测用的跨帧状态：必须放在 while 循环外，否则每帧都被清零
    int    frames = 0;            // 已累计的有效帧数（只增不减）
    int    n    = 0;              // 最近3帧的写指针 0/1/2
    double sx[3] = {0,0,0};       // 最近3帧装甲板中点的x
    double sy[3] = {0,0,0};       // 最近3帧装甲板中点的y
    double st[3] = {0,0,0};       // 对应时间(ms)
    double pxa = 0, pxv = 0;      // 平滑后的x加速度、速度
    double pya = 0, pyv = 0;      // 平滑后的y加速度、速度
    double sz[3] = {0,0,0};       // 最近3帧装甲板距离Z
    double pza = 0, pzv = 0;      // 平滑后的z加速度、速度
    double yaw_out = 0.0, pitch_out = 0.0;   // 最近一次解算出的控制角（跨帧保持，没目标时不会把云台拉回0）
    double yaw_rate = 0.0, pitch_rate = 0.0; // 最近一次解算出的角速度(rad/s)，用于记忆跟踪
    double last_ang_t = 0.0;                 // 上次更新角度的时刻(ms)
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
        bool detected = false;   // 这一帧有没有配出装甲板

    //--------------------------------------------------------------------------------------------------------------------------------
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

    //6.筛选：先留出所有"竖长条"候选，再按几何配对挑出中间那两根
    struct BarInfo {
        int idx;              // contours 下标
        cv::Rect box;
        float h, cx, cy;      // 灯条长度、中心
    };
    std::vector<BarInfo> bars;
    for (int i = 0; i < (int)contours.size(); i++) {
        const auto& contour = contours[i];
        double area = cv::contourArea(contour);
        if (area < 4) continue;
        cv::RotatedRect rbox = cv::minAreaRect(contour);
        float bw = rbox.size.width, bh = rbox.size.height;
        if (bw < 1.0f || bh < 1.0f) continue;
        float h = std::max(bw, bh), w = std::min(bw, bh);
        float aspect = h / w;
        if (aspect < 1.5f || aspect > 12.0f) continue;   // 1像素宽的远距离灯条 aspect 能到10，上限放到12
        double extent = area / (double)(bw * bh);
        if (extent < 0.4) continue;                      // 斜侧面灯条填充率低，先被这条剔掉
        cv::Rect box = cv::boundingRect(contour);
        bars.push_back({i, box, h, box.x + box.width * 0.5f, box.y + box.height * 0.5f});
    }
    //
    //中间两根：高度接近、上下沿对齐、间距约为灯条高度的2.2倍（中间正好夹着数字3）
    std::vector<std::vector<cv::Point>> filtered_contours;
    float best_score = 1e9f;
    int bi = -1, bj = -1;
    //遍历一遍找配对
    for (int i = 0; i < (int)bars.size(); i++) {
        for (int j = i + 1; j < (int)bars.size(); j++) {
            float hAvg = 0.5f * (bars[i].h + bars[j].h);
            if (hAvg < 4.0f) continue;
            float gap = std::fabs(bars[i].cx - bars[j].cx);
            float dy  = std::fabs(bars[i].cy - bars[j].cy);
            float dh  = std::fabs(bars[i].h  - bars[j].h);
            if (gap < 1.2f * hAvg || gap > 3.5f * hAvg) continue;   // 太近=同一根断裂，太远=侧板灯条
            if (dy  > 0.35f * hAvg) continue;                        // 上下沿不齐的是斜侧板
            float score = dh / hAvg + dy / hAvg + std::fabs(gap - 2.2f * hAvg) / hAvg;
            if (score < best_score) { best_score = score; bi = bars[i].idx; bj = bars[j].idx; }
        }
    }
    
    if (bi >= 0 && bj >= 0) {
        filtered_contours.push_back(contours[bi]);
        filtered_contours.push_back(contours[bj]);
        //算距离
        cv::Moments ma = cv::moments(contours[bi]);
        cv::Moments mb = cv::moments(contours[bj]);
        pnp pnp_armour;
        cv::Rect r1 = cv::boundingRect(contours[bi]);
        cv::Rect r2 = cv::boundingRect(contours[bj]);
        pnp_armour.fx1 = std::min((double)r1.x, (double)r2.x);
        pnp_armour.fx2 = std::max((double)(r1.x+r1.width), (double)(r2.x+r2.width));
        pnp_armour.fy  = 0.5 * ((r1.y + r1.height*0.5) + (r2.y + r2.height*0.5));
        //暂且信任考核软件里的敌方距离
        //后续证明这个距离不可信，我让黑化大肥鱼测试几次估算一下装甲板宽度
        //W估计为0.125 结合标准小装甲板尺寸，定为136
        pnp_armour.w_px=(uint16_t)(pnp_armour.fx2-pnp_armour.fx1);
        pnp_armour.W=0.136;
        pnp_armour.Z=1440* pnp_armour.W/pnp_armour.w_px;
        //1.计算中点
        
        if (ma.m00 > 0 && mb.m00 > 0) {
            double cx = 0.5 * (ma.m10 / ma.m00 + mb.m10 / mb.m00);
            double cy = 0.5 * (ma.m01 / ma.m00 + mb.m01 / mb.m00);
            double t  = frame.timestamp_us / 1e6;

            //2.预测，暂定发射+子弹运行时间为1s
            double cz = pnp_armour.Z;
            if (frames < 3) {
                sx[frames] = cx; sy[frames] = cy; sz[frames] = cz; st[frames] = t;
            } else {
                sx[0]=sx[1]; sx[1]=sx[2]; sy[0]=sy[1]; sy[1]=sy[2]; sz[0]=sz[1]; sz[1]=sz[2]; st[0]=st[1]; st[1]=st[2];
                sx[2]=cx; sy[2]=cy; sz[2]=cz; st[2]=t;
            }
            frames++;
            if (frames >= 3 && st[2] > st[1] && st[1] > st[0]) {
                double dt1 = st[2]-st[1], dt2 = st[1]-st[0];
                double vx = (sx[2]-sx[1])/dt1, vx0 = (sx[1]-sx[0])/dt2;
                double vy = (sy[2]-sy[1])/dt1, vy0 = (sy[1]-sy[0])/dt2;
                double vz = (sz[2]-sz[1])/dt1, vz0 = (sz[1]-sz[0])/dt2;
                double ax = (vx-vx0) / ((dt1+dt2)/2.0);
                double ay = (vy-vy0) / ((dt1+dt2)/2.0);
                double az = (vz-vz0) / ((dt1+dt2)/2.0);
                if (frames == 3) { pxa=ax; pxv=vx; pya=ay; pyv=vy; pza=az; pzv=vz; }
                else {
                    pxa=0.7*ax+0.3*pxa; pxv=0.7*vx+0.3*pxv;
                    pya=0.7*ay+0.3*pya; pyv=0.7*vy+0.3*pyv;
                    pza=0.7*az+0.3*pza; pzv=0.7*vz+0.3*pzv;
                }
                double latency = (st[2] > st[1]) ? (st[2]-st[1]) : 0.0;   // 控制滞后≈一帧间隔(ms)
                double lead = cz/v_shoot*1000.0*cos(pitch_out)+50+latency;   // ms（cz单位m，v_shoot单位m/s，乘1000换成ms）
                double pred_z = sz[2] + pzv*lead + 0.5*pza*lead*lead;
                //z 方向迭代4次
                for (int it = 1; it < 4; ++it) {
                    lead = pred_z/v_shoot*1000.0+50+latency;
                    pred_z = sz[2] + pzv*lead + 0.5*pza*lead*lead;
                }
                double pred_x = sx[2] + pxv*lead + 0.5*pxa*lead*lead;
                double pred_y = sy[2] + pyv*lead + 0.5*pya*lead*lead;
                double dy=4.90*(lead/1000.0)*(lead/1000.0);   // 下坠量: 0.5*g*t^2，lead 是ms，先换成秒
                std::cout << "now(" << sx[2] << "," << sy[2] << "," << sz[2] << ") pred("
                          << pred_x << "," << pred_y << "," << pred_z << ") v("
                          << pxv << "," << pyv << "," << pzv<< ")" << std::endl;
            //坐标变换：像素 -> 相机系方向 -> 云台系 -> 世界系
            double fx=1303.675324;
            double fy=1303.675324;
            double f_x=pred_x-720.0;      //右为正
            double f_y=pred_y-540.0-dy;      //下为正,未引用重力，暂用增量代替
            //相机系：x右 y下 z前
            ///补充发弹条件
            if(f_x>-50&&f_x<50&&f_y>-40&&f_y<40)
            {
                shoot=true;
            }
            Eigen::Vector3d p_cam(f_x/fx, f_y/fy, 1.0);
            p_cam.normalize();
            Eigen::Vector3d p_imu(
                 pred_z * p_cam.z(),      //前
                -pred_z * p_cam.x(),      //左
                -pred_z * p_cam.y());     //上
            p_imu += Eigen::Vector3d(0.060025, 0.002017, 0.196342);

            Eigen::Quaterniond gimbal(
                frame.gimbal_quat[0],
                frame.gimbal_quat[1],
                frame.gimbal_quat[2],
                frame.gimbal_quat[3]
            );
            Eigen::Vector3d p_world = gimbal * p_imu;
            double new_yaw   = std::atan2(p_world.y(),p_world.x());
            double new_pitch = std::atan2(p_world.z(),std::hypot(p_world.x(),p_world.y()));
            
            if (last_ang_t > 0 && t > last_ang_t) {
                double dts = (t - last_ang_t) / 1000.0;
                yaw_rate   = (new_yaw   - yaw_out)   / dts;
                pitch_rate = (new_pitch - pitch_out) / dts;
                if (yaw_rate   >  5.0) yaw_rate   =  5.0;   if (yaw_rate   < -5.0) yaw_rate   = -5.0;
                if (pitch_rate >  5.0) pitch_rate =  5.0;   if (pitch_rate < -5.0) pitch_rate = -5.0;
            }
            yaw_out   = new_yaw;
            pitch_out = new_pitch;
            last_ang_t = t;
            detected = true;
    
            } else {
                std::cout << "now(" << cx << "," << cy <<","<<cz<< ") frames=" << frames << std::endl;
            }
    
           
        }
        //lead采用迭代两次的方法，暂时忽略阻力和俯仰角
        //当前仅进行预测，暂未应用卡尔曼滤波
        
    }



    
        //5.记忆跟踪：这一帧没检出目标时，用最近一次角速度继续外推云台角
        {
            double tpub = frame.timestamp_us / 1e6;
            if (!detected && last_ang_t > 0 && tpub > last_ang_t) {
                double dt = (tpub - last_ang_t) / 1000.0;
                if (dt > 1.5) dt = 1.5;                    //无检出太久就不再外推，避免飞掉
                yaw_out   += yaw_rate   * dt;
                pitch_out += pitch_rate * dt;
                if (yaw_out   >  1.2) yaw_out   =  1.2;    if (yaw_out   < -1.2) yaw_out   = -1.2;
                if (pitch_out >  0.6) pitch_out =  0.6;    if (pitch_out < -0.6) pitch_out = -0.6;
                last_ang_t = tpub;
            }
        }

        //控制指令：这一帧算没算出目标都要回，否则仿真器会停在“等待自瞄帧”不再发下一帧
        ControlCmd cmd;
        cmd.frame_id = frame.frame_id;
        cmd.mode = 1+shoot;                    // 1=只瞄 2=瞄+开火
        cmd.target_yaw = yaw_out;
        cmd.target_pitch = pitch_out;
        publish_control(meta->control, cmd);
        shoot=false;
    }
    }
    return 0;
}