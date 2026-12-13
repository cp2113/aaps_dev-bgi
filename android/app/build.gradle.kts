plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("com.chaquo.python")
}

val generatedPythonDir = layout.buildDirectory.get().asFile.resolve("generated/dev_bgi_py")
val sourceScript = rootProject.layout.projectDirectory.file("../dev-bgi.py").asFile

val syncDevBgiPython by tasks.registering(Copy::class) {
    doFirst {
        require(sourceScript.exists()) {
            "Nem található a forrás script: ${sourceScript.absolutePath}"
        }
    }
    from(sourceScript)
    into(generatedPythonDir)
    rename { "dev_bgi_orig.py" }
}

tasks.matching {
    it.name != "syncDevBgiPython" && (it.name.contains("Python") || it.name == "preBuild")
}.configureEach {
    dependsOn(syncDevBgiPython)
}

android {
    namespace = "hu.aaps.devbgi"
    compileSdk = 35

    defaultConfig {
        applicationId = "hu.aaps.devbgi"
        minSdk = 24
        targetSdk = 35
        versionCode = 1
        versionName = "1.0.0"

        ndk {
            abiFilters += listOf("arm64-v8a")
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlinOptions {
        jvmTarget = "17"
    }
}

chaquopy {
    defaultConfig {
        version = "3.13"
        pip {
            install("requests")
            install("numpy")
            install("pandas")
            install("matplotlib")
            install("tzdata")
        }
    }
    sourceSets {
        getByName("main") {
            srcDir("src/main/python")
            srcDir(generatedPythonDir)
        }
    }
}

dependencies {
    implementation("androidx.core:core-ktx:1.13.1")
    implementation("androidx.appcompat:appcompat:1.7.0")
    implementation("com.google.android.material:material:1.12.0")
}
