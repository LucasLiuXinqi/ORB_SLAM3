/**
 * Mono-inertial localization against a pre-built stereo map.
 * Phase 2 of the stereo-map / mono-localize workflow.
 *
 * Usage: ./mono_inertial_localize_tum_vi vocabulary settings
 *        cam0_folder cam0_timestamps imu_data [trajectory_name]
 *
 * The settings YAML must contain System.LoadAtlasFromFile pointing to
 * a .osa atlas built by the stereo-inertial mapping phase.
 * Run from the directory containing the .osa file.
 */

#include <iostream>
#include <algorithm>
#include <fstream>
#include <chrono>
#include <ctime>
#include <sstream>

#include <opencv2/core/core.hpp>

#include <System.h>
#include "ImuTypes.h"

using namespace std;

void LoadImages(const string &strImagePath, const string &strPathTimes,
                vector<string> &vstrImages, vector<double> &vTimeStamps);

void LoadIMU(const string &strImuPath, vector<double> &vTimeStamps,
             vector<cv::Point3f> &vAcc, vector<cv::Point3f> &vGyro);

int main(int argc, char **argv)
{
    if(argc < 6)
    {
        cerr << endl << "Usage: ./mono_inertial_localize_tum_vi"
             << " path_to_vocabulary path_to_settings"
             << " path_to_cam0_folder path_to_timestamps path_to_imu_data"
             << " [trajectory_file_name]" << endl;
        return 1;
    }

    string file_name;
    if(argc >= 7)
        file_name = string(argv[6]);

    // Load images
    vector<string> vstrImageFilenames;
    vector<double> vTimestampsCam;
    cout << "Loading images..." << endl;
    LoadImages(string(argv[3]), string(argv[4]), vstrImageFilenames, vTimestampsCam);
    cout << "LOADED " << vstrImageFilenames.size() << " images" << endl;

    // Load IMU
    vector<double> vTimestampsImu;
    vector<cv::Point3f> vAcc, vGyro;
    cout << "Loading IMU..." << endl;
    LoadIMU(string(argv[5]), vTimestampsImu, vAcc, vGyro);
    cout << "LOADED " << vTimestampsImu.size() << " IMU measurements" << endl;

    int nImages = vstrImageFilenames.size();
    int nImu = vTimestampsImu.size();

    if(nImages <= 0 || nImu <= 0)
    {
        cerr << "ERROR: Failed to load images or IMU" << endl;
        return 1;
    }

    // Find first IMU measurement before first image
    int first_imu = 0;
    while(vTimestampsImu[first_imu] <= vTimestampsCam[0])
        first_imu++;
    first_imu--;

    // Create SLAM system (atlas loaded automatically from YAML config)
    ORB_SLAM3::System SLAM(argv[1], argv[2], ORB_SLAM3::System::IMU_MONOCULAR, true);
    float imageScale = SLAM.GetImageScale();

    if(!SLAM.isAtlasLoaded())
    {
        cerr << "WARNING: No atlas loaded. Check System.LoadAtlasFromFile in settings." << endl;
        cerr << "Running as standard mono-inertial SLAM." << endl;
    }

    // Tracking time statistics
    vector<float> vTimesTrack;
    vTimesTrack.resize(nImages);

    cout << endl << "-------" << endl;
    cout.precision(17);

    // Main loop
    cv::Mat im;
    vector<ORB_SLAM3::IMU::Point> vImuMeas;
    cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE(3.0, cv::Size(8, 8));

    for(int ni = 0; ni < nImages; ni++)
    {
        // Read image
        im = cv::imread(vstrImageFilenames[ni], cv::IMREAD_GRAYSCALE);
        if(im.empty())
        {
            cerr << endl << "Failed to load image at: " << vstrImageFilenames[ni] << endl;
            return 1;
        }

        // CLAHE enhancement
        clahe->apply(im, im);

        double tframe = vTimestampsCam[ni];

        // Collect IMU measurements since last frame
        vImuMeas.clear();
        if(ni > 0)
        {
            while(vTimestampsImu[first_imu] <= vTimestampsCam[ni])
            {
                vImuMeas.push_back(ORB_SLAM3::IMU::Point(
                    vAcc[first_imu].x, vAcc[first_imu].y, vAcc[first_imu].z,
                    vGyro[first_imu].x, vGyro[first_imu].y, vGyro[first_imu].z,
                    vTimestampsImu[first_imu]));
                first_imu++;
            }
        }

        // Resize if needed
        if(imageScale != 1.f)
        {
            int width = im.cols * imageScale;
            int height = im.rows * imageScale;
            cv::resize(im, im, cv::Size(width, height));
        }

        // Track
        std::chrono::steady_clock::time_point t1 = std::chrono::steady_clock::now();
        SLAM.TrackMonocular(im, tframe, vImuMeas);
        std::chrono::steady_clock::time_point t2 = std::chrono::steady_clock::now();

        double ttrack = std::chrono::duration_cast<std::chrono::duration<double>>(t2 - t1).count();
        vTimesTrack[ni] = ttrack;

        // Wait to simulate real-time
        double T = 0;
        if(ni < nImages - 1)
            T = vTimestampsCam[ni + 1] - tframe;
        else if(ni > 0)
            T = tframe - vTimestampsCam[ni - 1];

        if(ttrack < T)
            usleep((T - ttrack) * 1e6);
    }

    // Save trajectory BEFORE shutdown (PreSave can corrupt data)
    if(!file_name.empty())
    {
        const string kf_file = "kf_" + file_name + ".txt";
        const string f_file = "f_" + file_name + ".txt";
        SLAM.SaveTrajectoryEuRoC(f_file);
        SLAM.SaveKeyFrameTrajectoryEuRoC(kf_file);
    }
    else
    {
        SLAM.SaveTrajectoryEuRoC("CameraTrajectory.txt");
        SLAM.SaveKeyFrameTrajectoryEuRoC("KeyFrameTrajectory.txt");
    }

    // Shutdown (atlas save happens here if configured)
    SLAM.Shutdown();

    // Timing statistics
    sort(vTimesTrack.begin(), vTimesTrack.end());
    float totaltime = 0;
    for(int ni = 0; ni < nImages; ni++)
        totaltime += vTimesTrack[ni];
    cout << "-------" << endl;
    cout << "median tracking time: " << vTimesTrack[nImages / 2] << endl;
    cout << "mean tracking time: " << totaltime / nImages << endl;

    return 0;
}

void LoadImages(const string &strImagePath, const string &strPathTimes,
                vector<string> &vstrImages, vector<double> &vTimeStamps)
{
    ifstream fTimes;
    fTimes.open(strPathTimes.c_str());
    vTimeStamps.reserve(5000);
    vstrImages.reserve(5000);
    while(!fTimes.eof())
    {
        string s;
        getline(fTimes, s);
        if(!s.empty())
        {
            if(s[0] == '#')
                continue;
            int pos = s.find(' ');
            string item = s.substr(0, pos);
            vstrImages.push_back(strImagePath + "/" + item + ".png");
            double t = stod(item);
            vTimeStamps.push_back(t / 1e9);
        }
    }
}

void LoadIMU(const string &strImuPath, vector<double> &vTimeStamps,
             vector<cv::Point3f> &vAcc, vector<cv::Point3f> &vGyro)
{
    ifstream fImu;
    fImu.open(strImuPath.c_str());
    vTimeStamps.reserve(5000);
    vAcc.reserve(5000);
    vGyro.reserve(5000);

    while(!fImu.eof())
    {
        string s;
        getline(fImu, s);
        if(s.empty() || s[0] == '#')
            continue;

        string item;
        size_t pos = 0;
        double data[7];
        int count = 0;
        while((pos = s.find(',')) != string::npos) {
            item = s.substr(0, pos);
            data[count++] = stod(item);
            s.erase(0, pos + 1);
        }
        item = s.substr(0, pos);
        data[6] = stod(item);

        vTimeStamps.push_back(data[0] / 1e9);
        vAcc.push_back(cv::Point3f(data[4], data[5], data[6]));
        vGyro.push_back(cv::Point3f(data[1], data[2], data[3]));
    }
}
