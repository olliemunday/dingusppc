#include <cstdlib>
#include <devices/video/display.h>
#include <loguru.hpp>
#include <emscripten.h>
#include <cinttypes>
extern uint64_t g_rt_idle_ns;

// Use xxHash in inline mode to avoid having to include a separate .c file.
#define XXH_STATIC_LINKING_ONLY
#define XXH_INLINE_ALL
#include <thirdparty/xxHash/xxhash.h>

bool g_auto_grab_mouse = false;

class Display::Impl
{
public:
    std::unique_ptr<uint8_t[]> frame_buffer;
    int frame_buffer_size;
    int frame_buffer_width;
    int frame_buffer_height;
    int frame_buffer_pitch;
    XXH64_hash_t last_update_hash;

    // Hardware cursor image, already in RGBA byte order.
    std::unique_ptr<uint8_t[]> cursor_buffer;
    int cursor_width = 0;
    int cursor_height = 0;
    bool cursor_image_changed = false;

    // Pixels under the composited cursor, restored before the next update so
    // the frame buffer can be updated in bands without leaving cursor trails.
    std::unique_ptr<uint8_t[]> under_cursor;
    int under_x0 = 0, under_y0 = 0, under_x1 = 0, under_y1 = 0;
    bool under_valid = false;

    bool last_cursor_on = false;
    int last_cursor_x = 0, last_cursor_y = 0;
};

// Guest frames are ARGB as little-endian words (BGRA bytes); the JS side
// wants RGBA bytes with opaque alpha.
static inline void bgra_to_rgba_rows(uint8_t* buf, int pitch, int y0, int y1, int width) {
    for (int y = y0; y < y1; y++) {
        uint32_t* p = (uint32_t*)(buf + (size_t)y * pitch);
        for (int x = 0; x < width; x++) {
            uint32_t v = p[x];
            p[x] = (v & 0x0000ff00u) | ((v >> 16) & 0xffu) | ((v & 0xffu) << 16) | 0xff000000u;
        }
    }
}

Display::Display(): impl(std::make_unique<Impl>())
{
    // No-op in JS
}

Display::~Display() {
    // No-op in JS
}

bool Display::configure(int width, int height)
{
    bool is_initialization = impl->frame_buffer.get() == nullptr;
    impl->frame_buffer_width = width;
    impl->frame_buffer_height = height;
    impl->frame_buffer_pitch = width * 4;
    impl->frame_buffer_size = height * impl->frame_buffer_pitch;
    impl->frame_buffer = std::make_unique<uint8_t[]>(impl->frame_buffer_size);
    impl->last_update_hash = 0;
    impl->under_valid = false;
    impl->last_cursor_on = false;
    EM_ASM_({ workerApi.didOpenVideo($0, $1); }, width, height);
    return is_initialization;
}

void Display::handle_events(const WindowEvent& wnd_event)
{
    // No-op in JS
}

void Display::blank()
{
    // Replace contents with opaque black.
    uint8_t *frame_buffer = impl->frame_buffer.get();
    int frame_buffer_size = impl->frame_buffer_size;
    for (int i = 0; i < frame_buffer_size; i += 4) {
        frame_buffer[i] = 0x00;
        frame_buffer[i + 1] = 0x00;
        frame_buffer[i + 2] = 0x00;
        frame_buffer[i + 3] = 0xff;
    }
    impl->last_update_hash = XXH3_64bits(frame_buffer, frame_buffer_size);
    impl->under_valid = false;
    impl->last_cursor_on = false;
    EM_ASM_({ workerApi.blit($0, $1); }, frame_buffer, frame_buffer_size);
}

void Display::black()
{
    blank();
}

bool Display::shot_pending()
{
    // Headless screenshots are a native-only debugging aid.
    return false;
}

void Display::update(std::function<void(uint8_t *dst_buf, int dst_pitch)> convert_fb_cb,
                     std::function<void(uint8_t *dst_buf, int dst_pitch)> cursor_ovl_cb,
                     bool draw_hw_cursor, int cursor_x, int cursor_y,
                     bool fb_known_to_be_changed)
{
    Impl* d = impl.get();
    uint8_t *frame_buffer = d->frame_buffer.get();
    const int W = d->frame_buffer_width;
    const int H = d->frame_buffer_height;
    const int pitch = d->frame_buffer_pitch;

    bool has_cursor = draw_hw_cursor && d->cursor_buffer && d->cursor_width > 0;
    bool cursor_moved = has_cursor != d->last_cursor_on || d->cursor_image_changed ||
        (has_cursor && (cursor_x != d->last_cursor_x || cursor_y != d->last_cursor_y));

    // A null convert_fb_cb means the guest framebuffer has not changed since
    // the last update (videoctrl change detection).
    if (!convert_fb_cb && !cursor_moved) {
        this->update_skipped();
        return;
    }

    int dy0 = H, dy1 = 0; // dirty rows
    auto extend = [&](int a, int b) { dy0 = std::min(dy0, a); dy1 = std::max(dy1, b); };

    // Take the cursor out of the frame first.
    if (d->under_valid) {
        int row_bytes = (d->under_x1 - d->under_x0) * 4;
        for (int y = d->under_y0; y < d->under_y1; y++)
            memcpy(frame_buffer + (size_t)y * pitch + d->under_x0 * 4,
                   d->under_cursor.get() + (size_t)(y - d->under_y0) * row_bytes, row_bytes);
        extend(d->under_y0, d->under_y1);
        d->under_valid = false;
    }

    if (convert_fb_cb) {
        convert_fb_cb(frame_buffer, pitch);
        int y0 = std::max(0, std::min(this->dirty_y0, H));
        int y1 = std::max(y0, std::min(this->dirty_y1, H));
        if (cursor_ovl_cb != nullptr) {
            cursor_ovl_cb(frame_buffer, pitch);
            y0 = 0;
            y1 = H;
        }
        bgra_to_rgba_rows(frame_buffer, pitch, y0, y1, W);
        extend(y0, y1);

        if (!fb_known_to_be_changed && cursor_ovl_cb != nullptr && !cursor_moved) {
            XXH64_hash_t update_hash = XXH3_64bits(frame_buffer, d->frame_buffer_size);
            if (update_hash == d->last_update_hash) {
                this->update_skipped();
                return;
            }
            d->last_update_hash = update_hash;
        }
    }

    if (has_cursor) {
        int cx0 = std::max(0, cursor_x), cy0 = std::max(0, cursor_y);
        int cx1 = std::min(W, cursor_x + d->cursor_width);
        int cy1 = std::min(H, cursor_y + d->cursor_height);
        if (cx0 < cx1 && cy0 < cy1) {
            int row_bytes = (cx1 - cx0) * 4;
            int cursor_pitch = d->cursor_width * 4;
            const uint8_t* cbuf = d->cursor_buffer.get();
            uint8_t* under = d->under_cursor.get();
            for (int y = cy0; y < cy1; y++) {
                uint8_t* dst = frame_buffer + (size_t)y * pitch + cx0 * 4;
                memcpy(under + (size_t)(y - cy0) * row_bytes, dst, row_bytes);
                const uint8_t* src = cbuf + (size_t)(y - cursor_y) * cursor_pitch + (cx0 - cursor_x) * 4;
                for (int x = 0; x < cx1 - cx0; x++, src += 4, dst += 4) {
                    uint8_t alpha = src[3];
                    if (alpha == 0)
                        continue;
                    if (alpha == 0xff) {
                        dst[0] = src[0];
                        dst[1] = src[1];
                        dst[2] = src[2];
                    } else {
                        dst[0] = (dst[0] * (0xff - alpha) + src[0] * alpha) / 0xff;
                        dst[1] = (dst[1] * (0xff - alpha) + src[1] * alpha) / 0xff;
                        dst[2] = (dst[2] * (0xff - alpha) + src[2] * alpha) / 0xff;
                    }
                }
            }
            d->under_x0 = cx0; d->under_y0 = cy0;
            d->under_x1 = cx1; d->under_y1 = cy1;
            d->under_valid = true;
            extend(cy0, cy1);
        }
    }

    // Test automation: post the hardware cursor position to the page
    // (opt-in with --env DPPC_POST_CURSOR=1).
    static const bool post_cursor = getenv("DPPC_POST_CURSOR") != nullptr;
    // also every 0.5 s, so that the idle time stays current while the cursor rests
    static double last_post;
    const double post_now = post_cursor ? emscripten_get_now() : 0;
    const bool post_due = post_cursor && post_now - last_post > 500;
    if (post_due || (post_cursor && cursor_moved)) last_post = post_now;
    if (post_cursor && has_cursor && (cursor_moved || post_due))
        EM_ASM({ postMessage({type: "dppc_cursor", v: $0, idle: $1, io: globalThis.__dppcChunkMs || 0}); },
            ((cursor_x + 1024) << 16) | (cursor_y + 1024), (double)g_rt_idle_ns / 1e6);
    d->last_cursor_on = has_cursor;
    d->last_cursor_x = cursor_x;
    d->last_cursor_y = cursor_y;
    d->cursor_image_changed = false;

    if (dy0 >= dy1) {
        this->update_skipped();
        return;
    }
    EM_ASM_({ workerApi.blit($0, $1, {top: $2, left: 0, bottom: $3, right: $4}, $5); },
            frame_buffer, d->frame_buffer_size, dy0, dy1, W, pitch);
}

void Display::update_skipped()
{
    // Screen has not changed, but we still let the JS know so that it can
    // keep track of screen refreshes when deciding how long to idle for.
    EM_ASM({ workerApi.blit(0, 0); });
}

void Display::disp_setup_hw_cursor(std::function<void(uint8_t *dst_buf, int dst_pitch)> draw_hw_cursor, int cursor_width, int cursor_height)
{
    int cursor_pitch = cursor_width * 4;
    if (cursor_width != impl->cursor_width || cursor_height != impl->cursor_height ||
        !impl->cursor_buffer) {
        impl->cursor_width = cursor_width;
        impl->cursor_height = cursor_height;
        impl->cursor_buffer = std::make_unique<uint8_t[]>(cursor_pitch * cursor_height);
        // the saved underlay keeps its own geometry, so it stays valid
        std::unique_ptr<uint8_t[]> under = std::make_unique<uint8_t[]>(cursor_pitch * cursor_height);
        if (impl->under_valid) {
            int row_bytes = (impl->under_x1 - impl->under_x0) * 4;
            size_t old_bytes = (size_t)row_bytes * (impl->under_y1 - impl->under_y0);
            if (old_bytes <= (size_t)cursor_pitch * cursor_height)
                memcpy(under.get(), impl->under_cursor.get(), old_bytes);
            else
                impl->under_valid = false; // cannot happen with sane sizes
        }
        impl->under_cursor = std::move(under);
    }
    draw_hw_cursor(impl->cursor_buffer.get(), cursor_pitch);
    // Keep the alpha channel: it drives the blend.
    uint32_t* p = (uint32_t*)impl->cursor_buffer.get();
    for (int i = 0; i < cursor_width * cursor_height; i++) {
        uint32_t v = p[i];
        p[i] = (v & 0xff00ff00u) | ((v >> 16) & 0xffu) | ((v & 0xffu) << 16);
    }
    impl->cursor_image_changed = true;
}
