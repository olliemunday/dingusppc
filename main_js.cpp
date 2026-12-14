#include <main.h>
#include <devices/storage/cdromdrive.h>
#include <loguru.hpp>
#include <emscripten.h>
#include <iostream>
#include <string>

bool init() {
    LOG_F(INFO, "init()\n");

    loguru::set_fatal_handler([](const loguru::Message& message) {
        std::cerr << message.preamble << message.indentation << message.prefix << message.message << std::endl;
        // The abort() call that follows this handler will not have a detailed message, so report it here.
        std::string js_message = std::string(message.preamble) + message.prefix + message.message;
        EM_ASM_({ workerApi.setAbortError(UTF8ToString($0)); }, js_message.c_str());
    });

    // Tell the page when the disc tray opens or closes, so it can move the model's tray.
    CdromDrive::tray_listener = [](bool open) {
        EM_ASM_({ if (workerApi.cdromTrayChanged) workerApi.cdromTrayChanged(!!$0); }, open ? 1 : 0);
    };
    return true;
}

void cleanup() {
    LOG_F(INFO, "cleanup()\n");
}
