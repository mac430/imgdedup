cmake_minimum_required(VERSION 3.22.1)
project(imgdedup_sr)

# ncnn 預編譯版（Tencent/ncnn releases：ncnn-<版本>-android-vulkan.zip），由 GitHub Actions 下載解壓到這裡
set(ncnn_DIR ${CMAKE_SOURCE_DIR}/ncnn-android-vulkan/${ANDROID_ABI}/lib/cmake/ncnn)
find_package(ncnn REQUIRED)

add_library(imgdedup_sr SHARED sr_core.cpp jni_bridge.cpp)
target_link_libraries(imgdedup_sr ncnn android log)
target_link_options(imgdedup_sr PRIVATE "-Wl,-z,max-page-size=16384")
