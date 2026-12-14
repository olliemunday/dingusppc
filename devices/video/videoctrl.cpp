/*
DingusPPC - The Experimental PowerPC Macintosh emulator
Copyright (C) 2018-26 The DingusPPC Development Team
          (See CREDITS.MD for more details)

(You may also contact divingkxt or powermax2286 on Discord)

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program.  If not, see <https://www.gnu.org/licenses/>.
*/

/** @file Video Controller base class implementation. */

#include <core/memaccess.h>
#include <core/timermanager.h>
#include <devices/common/hwinterrupt.h>
#include <devices/video/displayid.h>
#include <devices/video/videoctrl.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <devices/memctrl/memctrlbase.h>

#include <cinttypes>
#include <regex>

VideoCtrlBase::VideoCtrlBase(int width, int height) : HWComponent("VideoCtrlBase")
{
    EventManager::get_instance()->add_window_handler(this, &VideoCtrlBase::handle_events);

    this->create_display_window(width, height);
    this->display.set_video_ctrl(this);
}

VideoCtrlBase::~VideoCtrlBase()
{
    this->stop_refresh_task();
}

void VideoCtrlBase::handle_events(const WindowEvent& wnd_event) {
    this->display.handle_events(wnd_event);
}

// TODO: consider renaming, since it's not always a window
void VideoCtrlBase::create_display_window(int width, int height)
{
    bool is_initialization = this->display.configure(width, height);
    this->fb_shadow.clear();
    if (is_initialization) {
        this->blank_on = true; // TODO: should be true!
        this->blank_display();
    }

    this->active_width  = width;
    this->active_height = height;
}

void VideoCtrlBase::blank_display() {
    this->display.blank();
    this->fb_shadow.clear();
}

void VideoCtrlBase::update_screen()
{
    if (std::getenv("DPPC_SHOT")) {
        static unsigned n = 0;
        if ((n++ % 600) == 0)
            LOG_F(WARNING, "headless: update_screen #%u blank=%d draw_fb=%d %dx%d",
                  n, this->blank_on, this->draw_fb, this->active_width, this->active_height);
    }
    if (this->blank_on) {
        this->display.blank();
        this->fb_shadow.clear(); // host copy is gone: full redraw on unblank
        return;
    }

    int cursor_x = 0;
    int cursor_y = 0;
    if (this->vidc_cursor_on) {
        this->vidc_get_cursor_position(cursor_x, cursor_y);
    }

    // Headless screenshots (DPPC_SHOT) need a periodic full redraw.
    static const bool force_draw = std::getenv("DPPC_SHOT") != nullptr;
    // Adapters without dynamic tracking rely on the shadow compare below, so
    // they are checked every frame.
    if (this->draw_fb || force_draw || !this->draw_fb_is_dynamic) {
        if (this->vidc_cursor_on && this->cursor_dirty) {
            this->vidc_setup_hw_cursor();
            this->cursor_dirty = false;
        }
        // Adapters without their own dirty tracking: compare the guest
        // framebuffer with the last converted copy and only convert/upload
        // when it changed. A software cursor overlay is drawn into the
        // texture, so frames with one are always converted.
        bool convert = true;
        this->display.dirty_y0 = 0;
        this->display.dirty_y1 = 1 << 30;
        if (!this->draw_fb_is_dynamic && this->cursor_ovl_cb == nullptr &&
            this->fb_ptr != nullptr && !Display::shot_pending())
            convert = this->fb_contents_changed();
#ifdef __EMSCRIPTEN__
        // The JS backend keeps its converted frame between updates, so only
        // the changed band of rows needs converting.
        if (convert && this->convert_fb_cb && this->fb_ptr &&
            (this->display.dirty_y0 > 0 || this->display.dirty_y1 < this->active_height)) {
            int y0 = this->display.dirty_y0, y1 = this->display.dirty_y1;
            auto band_cb = [this, y0, y1](uint8_t *dst_buf, int dst_pitch) {
                uint8_t* saved_ptr = this->fb_ptr;
                int saved_height   = this->active_height;
                this->fb_ptr        = saved_ptr + (size_t)y0 * this->fb_pitch;
                this->active_height = y1 - y0;
                this->convert_fb_cb(dst_buf + (size_t)y0 * dst_pitch, dst_pitch);
                this->fb_ptr        = saved_ptr;
                this->active_height = saved_height;
            };
            this->display.update(
                band_cb, this->cursor_ovl_cb,
                this->vidc_cursor_on, cursor_x, cursor_y,
                this->draw_fb_is_dynamic);
        } else
#endif
        if (convert) {
            this->display.update(
                this->convert_fb_cb, this->cursor_ovl_cb,
                this->vidc_cursor_on, cursor_x, cursor_y,
                this->draw_fb_is_dynamic);
        } else {
            this->display.update(
                nullptr, nullptr,
                this->vidc_cursor_on, cursor_x, cursor_y,
                this->draw_fb_is_dynamic);
        }
    } else if (this->draw_fb_is_dynamic) {
        this->display.update_skipped();
    }
}

// Equality test for guest framebuffer rows. Wasm's memcmp is a byte loop,
// so compare in 64-bit words there.
static inline bool fb_rows_equal(const uint8_t* a, const uint8_t* b, size_t n) {
#ifdef __EMSCRIPTEN__
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        uint64_t a0, a1, a2, a3, b0, b1, b2, b3;
        std::memcpy(&a0, a + i, 8);      std::memcpy(&b0, b + i, 8);
        std::memcpy(&a1, a + i + 8, 8);  std::memcpy(&b1, b + i + 8, 8);
        std::memcpy(&a2, a + i + 16, 8); std::memcpy(&b2, b + i + 16, 8);
        std::memcpy(&a3, a + i + 24, 8); std::memcpy(&b3, b + i + 24, 8);
        if ((a0 ^ b0) | (a1 ^ b1) | (a2 ^ b2) | (a3 ^ b3))
            return false;
    }
    for (; i < n; i++)
        if (a[i] != b[i])
            return false;
    return true;
#else
    return std::memcmp(a, b, n) == 0;
#endif
}

bool VideoCtrlBase::fb_contents_changed() {
    size_t pitch = (size_t)this->fb_pitch;
    int    height = this->active_height;
    size_t len = (size_t)height * pitch;
    if (this->fb_pitch <= 0 || height <= 0)
        return true;

    // Anything that affects conversion, plus a periodic refresh (about once
    // a second at 60 Hz) as a safety net for state not tracked here.
    if (this->fb_shadow.size() != len || this->shadow_fb_ptr != this->fb_ptr ||
        this->shadow_depth != this->pixel_depth ||
        this->shadow_format != this->pixel_format ||
        std::memcmp(this->pal_shadow, this->palette, sizeof(this->palette)) ||
        ++this->frames_since_convert >= 60) {
        this->fb_shadow.resize(len);
        std::memcpy(this->fb_shadow.data(), this->fb_ptr, len);
        std::memcpy(this->pal_shadow, this->palette, sizeof(this->palette));
        this->shadow_fb_ptr = this->fb_ptr;
        this->shadow_depth  = this->pixel_depth;
        this->shadow_format = this->pixel_format;
        this->frames_since_convert = 0;
        return true;
    }

    // Find the band of rows that changed: first from the top, last from the
    // bottom. Unchanged frames cost one compare pass and no copy.
    const uint8_t* cur = this->fb_ptr;
    uint8_t*       shd = this->fb_shadow.data();
    int y0 = 0;
    while (y0 < height && fb_rows_equal(cur + y0 * pitch, shd + y0 * pitch, pitch))
        y0++;
    if (y0 == height)
        return false;
    int y1 = height;
    while (y1 > y0 + 1 &&
           fb_rows_equal(cur + (y1 - 1) * pitch, shd + (y1 - 1) * pitch, pitch))
        y1--;

    std::memcpy(shd + y0 * pitch, cur + y0 * pitch, (size_t)(y1 - y0) * pitch);
    this->display.dirty_y0 = y0;
    this->display.dirty_y1 = y1;
    return true;
}

void VideoCtrlBase::set_draw_fb() {
    this->draw_fb = true;
}

void VideoCtrlBase::set_cursor_dirty() {
    this->cursor_dirty = true;
}

void VideoCtrlBase::set_cursor_enable(bool enable) {
    this->vidc_cursor_on = enable;
}

void VideoCtrlBase::start_refresh_task() {
    this->display.configure(this->active_width, this->active_height);
    this->fb_shadow.clear();

    // DPPC_REFRESH_HZ=<n>: run the refresh task (VBL interrupt + host screen
    // update) at least n times a second, whatever the guest programmed. Mac
    // OS X picks VESA 800x600 at 56 Hz on the emulated iMac monitor, which
    // caps on-screen animation at 56 frames a second.
    // The host screen is still updated at most ~60 times a second
    // (DPPC_SCREEN_HZ), every other tick at 120 Hz.
    float task_rate = this->refresh_rate;
    if (const char* e = getenv("DPPC_REFRESH_HZ"))
        task_rate = std::max(task_rate, strtof(e, nullptr));
#ifdef __EMSCRIPTEN__
    else   // browser build default: measured Dock magnification 44 -> 50 frames/s
        task_rate = std::max(task_rate, 120.0f);
#endif
    const char* se = getenv("DPPC_SCREEN_HZ");
    const float screen_hz = se ? strtof(se, nullptr) : 60.0f;
    // a little under one screen period, so timer jitter does not skip a slot
    const uint64_t min_update_gap = static_cast<uint64_t>(0.9f / screen_hz * NS_PER_SEC);
    uint64_t refresh_interval = static_cast<uint64_t>(1.0f / task_rate * NS_PER_SEC + 0.5);
    fprintf(stderr, "VIDEO refresh task: %dx%d at %.2f Hz (guest mode %.2f Hz)\n", this->active_width, this->active_height, (double)task_rate, (double)this->refresh_rate);
    if (this->vert_blank == 0) {
        LOG_F(ERROR, "Vertical blank is 0. Using 25 instead.");
        this->vert_blank = 25;
    }

    uint64_t vbl_duration = static_cast<uint64_t>((double)this->hori_total * this->vert_blank /
        this->pixel_clock * NS_PER_SEC + 0.5);
    TimerManager::get_instance()->add_cyclic_timer(
        this->refresh_timer,
        refresh_interval,
        [this, vbl_duration, min_update_gap](uint64_t timeout_ns, uint64_t) {
            this->frame_start_time = timeout_ns;
            this->vbl_cb(1); // assert VBL interrupt

            if (this->vbl_end_timer.active) {
                TimerManager::get_instance()->cancel_timer(this->vbl_end_timer);
            }
            TimerManager::get_instance()->add_absolute_timer(
                this->vbl_end_timer,
                timeout_ns + vbl_duration, 0,
                [this](uint64_t, uint64_t) {
                    this->vbl_cb(0); // deassert VBL interrupt
                }
            );

            if (timeout_ns - this->last_screen_update_ns >= min_update_gap) {
                this->last_screen_update_ns = timeout_ns;
                this->update_screen();
            }
        }
    );
}

void VideoCtrlBase::stop_refresh_task() {
    if (this->refresh_timer.active) {
        TimerManager::get_instance()->cancel_timer(this->refresh_timer);
    }
    if (this->vbl_end_timer.active) {
        TimerManager::get_instance()->cancel_timer(this->vbl_end_timer);
    }
}

void VideoCtrlBase::get_palette_color(uint8_t index, uint8_t& r, uint8_t& g,
                                       uint8_t& b, uint8_t& a)
{
    b =  this->palette[index] & 0xFFU;
    g = (this->palette[index] >>  8) & 0xFFU;
    r = (this->palette[index] >> 16) & 0xFFU;
    a = (this->palette[index] >> 24) & 0xFFU;
}

void VideoCtrlBase::set_palette_color(uint8_t index, uint8_t r, uint8_t g, uint8_t b, uint8_t a)
{
    this->palette[index] = (a << 24) | (r << 16) | (g << 8) | b;
}

void VideoCtrlBase::vidc_setup_hw_cursor(int cursor_width, int cursor_height)
{
    this->display.disp_setup_hw_cursor(
        [this](uint8_t *dst_buf, int dst_pitch) {
            this->vidc_draw_hw_cursor(dst_buf, dst_pitch);
        },
        cursor_width, cursor_height);
}

void VideoCtrlBase::convert_frame_1bpp_indexed(uint8_t *dst_buf, int dst_pitch)
{
    uint8_t *src_row, *dst_row;
    int     src_pitch;

    src_pitch = this->fb_pitch - ((this->active_width + 7) >> 3);
    dst_pitch = dst_pitch - 4 * this->active_width;

    src_row = this->fb_ptr - 1;
    dst_row = dst_buf;
    for (int h = this->active_height; h > 0; h--) {
        uint8_t bit = 0x00;
        uint8_t c;
        for (int x = this->active_width; x > 0; x--) {
            if (!bit) {
                src_row += 1;
                bit = 0x80;
                c = *src_row;
            }
            FB_WRITE(dst_row, this->palette[!!(c & bit)]);
            bit >>= 1;
            dst_row += 4;
        }
        src_row += src_pitch;
        dst_row += dst_pitch;
    }
}

void VideoCtrlBase::convert_frame_2bpp_indexed(uint8_t *dst_buf, int dst_pitch)
{
    uint8_t *src_row, *dst_row;
    int     src_pitch;

    src_pitch = this->fb_pitch - (this->active_width >> 2);
    dst_pitch = dst_pitch - 4 * this->active_width;

    src_row = this->fb_ptr;
    dst_row = dst_buf;
    for (int h = this->active_height; h > 0; h--) {
        uint8_t c;
        for (int x = this->active_width >> 2; x > 0; x--) {
            c = *src_row;
            FB_WRITE(dst_row, this->palette[c >> 6]);
            dst_row += 4;
            FB_WRITE(dst_row, this->palette[(c >> 4) & 3]);
            dst_row += 4;
            FB_WRITE(dst_row, this->palette[(c >> 2) & 3]);
            dst_row += 4;
            FB_WRITE(dst_row, this->palette[c & 3]);
            dst_row += 4;
            src_row += 1;
        }
        src_row += src_pitch;
        dst_row += dst_pitch;
    }
}

void VideoCtrlBase::convert_frame_4bpp_indexed(uint8_t *dst_buf, int dst_pitch)
{
    uint8_t *src_row, *dst_row;
    int     src_pitch;

    src_pitch = this->fb_pitch - (this->active_width >> 1);
    dst_pitch = dst_pitch - 4 * this->active_width;

    src_row = this->fb_ptr;
    dst_row = dst_buf;
    for (int h = this->active_height; h > 0; h--) {
        uint8_t c;
        for (int x = this->active_width >> 1; x > 0; x--) {
            c = *src_row;
            FB_WRITE(dst_row, this->palette[c >> 4]);
            dst_row += 4;
            FB_WRITE(dst_row, this->palette[c & 15]);
            dst_row += 4;
            src_row += 1;
        }
        src_row += src_pitch;
        dst_row += dst_pitch;
    }
}

void VideoCtrlBase::convert_frame_8bpp_indexed(uint8_t *dst_buf, int dst_pitch)
{
    uint8_t *src_row, *dst_row;
    int     src_pitch;

    src_pitch = this->fb_pitch - this->active_width;
    dst_pitch = dst_pitch - 4 * this->active_width;

    src_row = this->fb_ptr;
    dst_row = dst_buf;
    for (int h = this->active_height; h > 0; h--) {
        for (int x = this->active_width; x > 0; x--) {
            FB_WRITE(dst_row, this->palette[*src_row++]);
            dst_row += 4;
        }
        src_row += src_pitch;
        dst_row += dst_pitch;
    }
}

#if 0
// alternative version to the above but only works for little endian host
void VideoCtrlBase::convert_frame_8bpp_32LE_indexed(uint8_t *dst_buf, int dst_pitch)
{
    uint8_t *dst_row;
    uint32_t *src_row;
    int     src_pitch;

    src_pitch = this->fb_pitch - this->active_width;
    dst_pitch = dst_pitch - 4 * this->active_width;

    src_row = (uint32_t*)this->fb_ptr;
    dst_row = dst_buf;
    for (int h = this->active_height; h > 0; h--) {
        for (int x = this->active_width >> 2; x > 0; x--) {
            uint32_t pixels = *src_row++;
            FB_WRITE(dst_row     , this->palette[(uint8_t)(pixels      )]);
            FB_WRITE(dst_row +  4, this->palette[(uint8_t)(pixels >>  8)]);
            FB_WRITE(dst_row +  8, this->palette[(uint8_t)(pixels >> 16)]);
            FB_WRITE(dst_row + 12, this->palette[(uint8_t)(pixels >> 24)]);
            dst_row += 16;
        }
        src_row = (uint32_t*)((uint8_t*)src_row + src_pitch);
        dst_row += dst_pitch;
    }
}
#endif

// RGB332
void VideoCtrlBase::convert_frame_8bpp(uint8_t *dst_buf, int dst_pitch)
{
    uint8_t *src_row, *dst_row;
    int     src_pitch;

    src_pitch = this->fb_pitch - this->active_width;
    dst_pitch = dst_pitch - 4 * this->active_width;

    src_row = this->fb_ptr;
    dst_row = dst_buf;
    for (int h = this->active_height; h > 0; h--) {
        for (int x = this->active_width; x > 0; x--) {
            uint32_t c = *src_row++;
            uint32_t r = ((c << 16) & 0x00E00000) | ((c << 13) & 0x001C0000) | ((c << 10) & 0x00030000);
            uint32_t g = ((c << 11) & 0x0000E000) | ((c <<  8) & 0x00001C00) | ((c <<  5) & 0x00000300);
            uint32_t b = ((c <<  6) & 0x000000C0) | ((c <<  4) & 0x00000030) | ((c <<  2) & 0x0000000C) | (c & 0x00000003);
            FB_WRITE(dst_row, r | g | b);
            dst_row += 4;
        }
        src_row += src_pitch;
        dst_row += dst_pitch;
    }
}

#if SUPPORTS_MEMORY_CTRL_ENDIAN_MODE
bool VideoCtrlBase::needs_swap_endian() {
    extern MemCtrlBase* mem_ctrl_instance;
    return mem_ctrl_instance->needs_swap_endian(!this->framebuffer_in_main_memory());
}
#endif

// RGB555
template <VideoCtrlBase::fb_endian endian>
void VideoCtrlBase::convert_frame_15bpp(uint8_t *dst_buf, int dst_pitch, bool swapper)
{
#if SUPPORTS_MEMORY_CTRL_ENDIAN_MODE
    if (needs_swap_endian() && !swapper) {
        convert_frame_15bpp<endian == BE ? LE : BE>(dst_buf, dst_pitch, true);
        return;
    }
#endif

    uint8_t *src_row, *dst_row;
    int     src_pitch;

    src_pitch = this->fb_pitch - 2 * this->active_width;
    dst_pitch = dst_pitch - 4 * this->active_width;

    src_row = this->fb_ptr;
    dst_row = dst_buf;
    for (int h = this->active_height; h > 0; h--) {
        for (int x = this->active_width; x > 0; x--) {
            uint32_t c = (endian == BE) ? READ_WORD_BE_A(src_row) : READ_WORD_LE_A(src_row);
            uint32_t r = ((c << 9) & 0x00F80000) | ((c << 4) & 0x00070000);
            uint32_t g = ((c << 6) & 0x0000F800) | ((c << 1) & 0x00000700);
            uint32_t b = ((c << 3) & 0x000000F8) | ((c >> 2) & 0x00000007);
            FB_WRITE(dst_row, r | g | b);
            src_row += 2;
            dst_row += 4;
        }
        src_row += src_pitch;
        dst_row += dst_pitch;
    }
}
template void VideoCtrlBase::convert_frame_15bpp<VideoCtrlBase::BE>(uint8_t *dst_buf, int dst_pitch, bool swapper);
template void VideoCtrlBase::convert_frame_15bpp<VideoCtrlBase::LE>(uint8_t *dst_buf, int dst_pitch, bool swapper);

// RGB565
template <VideoCtrlBase::fb_endian endian>
void VideoCtrlBase::convert_frame_16bpp(uint8_t *dst_buf, int dst_pitch, bool swapper)
{
#if SUPPORTS_MEMORY_CTRL_ENDIAN_MODE
    if (needs_swap_endian() && !swapper) {
        convert_frame_16bpp<endian == BE ? LE : BE>(dst_buf, dst_pitch, true);
        return;
    }
#endif

    uint8_t *src_row, *dst_row;
    int     src_pitch;

    src_pitch = this->fb_pitch - 2 * this->active_width;
    dst_pitch = dst_pitch - 4 * this->active_width;

    src_row = this->fb_ptr;
    dst_row = dst_buf;
    for (int h = this->active_height; h > 0; h--) {
        for (int x = this->active_width; x > 0; x--) {
            uint32_t c = (endian == BE) ? READ_WORD_BE_A(src_row) : READ_WORD_LE_A(src_row);
            uint32_t r = ((c << 8) & 0x00F80000) | ((c << 3) & 0x00070000);
            uint32_t g = ((c << 5) & 0x0000FC00) | ((c >> 1) & 0x00000300);
            uint32_t b = ((c << 3) & 0x000000F8) | ((c >> 2) & 0x00000007);
            FB_WRITE(dst_row, r | g | b);
            src_row += 2;
            dst_row += 4;
        }
        src_row += src_pitch;
        dst_row += dst_pitch;
    }
}
template void VideoCtrlBase::convert_frame_16bpp<VideoCtrlBase::BE>(uint8_t *dst_buf, int dst_pitch, bool swapper);
template void VideoCtrlBase::convert_frame_16bpp<VideoCtrlBase::LE>(uint8_t *dst_buf, int dst_pitch, bool swapper);


// RGB888
void VideoCtrlBase::convert_frame_24bpp(uint8_t *dst_buf, int dst_pitch)
{
    uint8_t *src_row, *dst_row;
    int     src_pitch;

    src_pitch = this->fb_pitch - 3 * this->active_width;
    dst_pitch = dst_pitch - 4 * this->active_width;

    src_row = this->fb_ptr;
    dst_row = dst_buf;
    for (int h = this->active_height; h > 0; h--) {
        for (int x = this->active_width; x > 0; x--) {
            uint32_t c = (src_row[0] << 16) | (src_row[1] << 8) | src_row[2];
            FB_WRITE(dst_row, c);
            src_row += 3;
            dst_row += 4;
        }
        src_row += src_pitch;
        dst_row += dst_pitch;
    }
}

// ARGB8888
template <VideoCtrlBase::fb_endian endian>
void VideoCtrlBase::convert_frame_32bpp(uint8_t *dst_buf, int dst_pitch, bool swapper)
{
#if SUPPORTS_MEMORY_CTRL_ENDIAN_MODE
    if (needs_swap_endian() && !swapper) {
        convert_frame_32bpp<endian == BE ? LE : BE>(dst_buf, dst_pitch, true);
        return;
    }
#endif

    uint32_t *src_row, *dst_row;
    int     src_pitch;

    src_pitch = this->fb_pitch - 4 * this->active_width;
    dst_pitch = dst_pitch - 4 * this->active_width;

    src_row = (uint32_t*)this->fb_ptr;
    dst_row = (uint32_t*)dst_buf;
    for (int h = this->active_height; h > 0; h--) {
        for (int x = this->active_width; x > 0; x--) {
            uint32_t c = (endian == BE) ? READ_DWORD_BE_A(src_row) : READ_DWORD_LE_A(src_row);
            FB_WRITE(dst_row, c);
            src_row++;
            dst_row++;
        }
        src_row = (uint32_t*)((uint8_t*)src_row + src_pitch);
        dst_row = (uint32_t*)((uint8_t*)dst_row + dst_pitch);
    }
}
template void VideoCtrlBase::convert_frame_32bpp<VideoCtrlBase::BE>(uint8_t *dst_buf, int dst_pitch, bool swapper);
template void VideoCtrlBase::convert_frame_32bpp<VideoCtrlBase::LE>(uint8_t *dst_buf, int dst_pitch, bool swapper);

int32_t VideoCtrlBase::parse_child_unit_address_string(const std::string unit_address_string, HWComponent*& hwc)
{
    std::regex unit_address_re("0*(0)", std::regex_constants::icase);
    std::smatch results;
    if (std::regex_match(unit_address_string, results, unit_address_re)) {
        return (int32_t)std::stol(results[1], nullptr, 10);
    } else {
        return -1;
    }
}

HWComponent* VideoCtrlBase::add_device(int32_t unit_address, HWComponent *dev_obj, const std::string &name)
{
    HWComponent *result = HWComponent::add_device(unit_address, dev_obj, name);
    DisplayID * disp_id = dynamic_cast<DisplayID*>(dev_obj);
    if (disp_id)
        disp_id->set_video_ctrl(this);
    return result;
}

int32_t PCIVideoCtrl::parse_child_unit_address_string(const std::string unit_address_string, HWComponent*& hwc) {
    int32_t result = VideoCtrlBase::parse_child_unit_address_string(unit_address_string, hwc);
    if (result < 0)
        result = PCIBase::parse_child_unit_address_string(unit_address_string, hwc);
    return result;
}
