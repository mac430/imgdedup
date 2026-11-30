plugins {
    id("com.android.application")
    id("com.chaquo.python")
}

// 版本號碼由 GitHub Actions 的執行編號決定：第 N 次建置 = 1.0.N
val buildNumber = (System.getenv("GITHUB_RUN_NUMBER") ?: "1").toInt()
val keystorePath: String? = System.getenv("SIGNING_KEYSTORE_PATH")

android {
    namespace = "io.github.mac430.imgdedup"
    compileSdk = 35
    // ncnn 預編譯檔用很新的 NDK 編譯，CI 會安裝最新 NDK 並透過 NDK_VERSION 指定
    System.getenv("NDK_VERSION")?.let { ndkVersion = it }

    defaultConfig {
        applicationId = "io.github.mac430.imgdedup"
        minSdk = 24
        targetSdk = 35
        versionCode = buildNumber
        versionName = "1.0.$buildNumber"
        ndk { abiFilters += listOf("arm64-v8a") }
        externalNativeBuild {
            cmake { arguments += listOf("-DANDROID_STL=c++_static") }
        }
    }

    // 超解析度原生程式（ncnn）；ncnn 預編譯檔與模型由 GitHub Actions 下載
    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "3.22.1"
        }
    }

    signingConfigs {
        create("release") {
            if (keystorePath != null) {
                storeFile = file(keystorePath)
                storeType = "pkcs12"
                storePassword = System.getenv("SIGNING_STORE_PASSWORD")
                keyAlias = System.getenv("SIGNING_KEY_ALIAS")
                keyPassword = System.getenv("SIGNING_KEY_PASSWORD")
            }
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            signingConfig = signingConfigs.getByName(if (keystorePath != null) "release" else "debug")
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
}

chaquopy {
    defaultConfig {
        version = "3.13"
        pip {
            install("numpy==1.26.2")
            install("pillow==11.0.0")
        }
    }
}

dependencies {
    // 統一 Kotlin 標準庫版本，避免 jdk7/jdk8 舊套件重複類別
    implementation(platform("org.jetbrains.kotlin:kotlin-bom:2.0.21"))
    implementation("androidx.core:core:1.15.0")
    implementation("androidx.activity:activity:1.9.3")
    implementation("androidx.work:work-runtime:2.10.0")
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.20.0")
}
