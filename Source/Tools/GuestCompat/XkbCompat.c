// SPDX-License-Identifier: MIT
/*
 * Xwayland omits physical XKB keyboard geometry. Older X11/GLFW applications
 * call XkbGetKeyboard(display, XkbAllComponentsMask, XkbUseCoreKbd) and
 * dereference the result without checking for NULL, crashing with SIGSEGV when
 * Xwayland rejects the geometry mask.
 */

struct _XDisplay;
struct _XkbDesc;

#define RTLD_NEXT ((void*)-1L)
#define XKB_ALL_COMPONENTS_MASK 0x7fu
#define XKB_GBN_GEOMETRY_MASK (1u << 6)
#define XKB_USE_CORE_KBD 0x100u

typedef struct _XkbDesc* (*XkbGetKeyboardFn)(struct _XDisplay*, unsigned int, unsigned int);
extern void* dlsym(void* handle, const char* symbol);

__attribute__((visibility("default"))) struct _XkbDesc* XkbGetKeyboard(struct _XDisplay* display, unsigned int which, unsigned int device_spec) {
  XkbGetKeyboardFn next = (XkbGetKeyboardFn)dlsym(RTLD_NEXT, "XkbGetKeyboard");
  if (!next) {
    return (struct _XkbDesc*)0;
  }

  struct _XkbDesc* desc = next(display, which, device_spec);
  if (!desc && which == XKB_ALL_COMPONENTS_MASK && device_spec == XKB_USE_CORE_KBD) {
    desc = next(display, which & ~XKB_GBN_GEOMETRY_MASK, device_spec);
  }
  return desc;
}
