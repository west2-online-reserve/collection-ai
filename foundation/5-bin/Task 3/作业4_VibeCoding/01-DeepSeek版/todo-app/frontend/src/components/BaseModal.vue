<script setup>
import { nextTick, onBeforeUnmount, ref, watch } from 'vue';

/**
 * 无障碍弹窗基座：
 *  - Teleport 到 body，role="dialog" + aria-modal + aria-labelledby/describedby；
 *  - 打开时记录触发元素、锁定背景滚动并把 #app 设为 inert；关闭时恢复焦点
 *    （触发元素若已随事项删除而移除，则回退到 #list-panel）；
 *  - Tab / Shift+Tab 在弹窗内循环，Escape 与点击遮罩关闭；busy 时都忽略；
 *  - 初始焦点交给带 data-autofocus 的控件，否则第一个可聚焦控件。
 */
const props = defineProps({
  open: { type: Boolean, default: false },
  busy: { type: Boolean, default: false },
  testId: { type: String, default: 'dialog' },
  labelledBy: { type: String, default: null },
  describedBy: { type: String, default: null },
  fallbackSelector: { type: String, default: '#list-panel' },
  panelClass: { type: String, default: '' },
});

const emit = defineEmits(['close']);

const dialogEl = ref(null);
let lastFocused = null;
let appRoot = null;
let scrollLocked = false;
let focusTimer = null;

const FOCUSABLE =
  'a[href], button:not([disabled]), input:not([disabled]):not([type="hidden"]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])';

function getFocusable(root) {
  if (!root) return [];
  return Array.from(root.querySelectorAll(FOCUSABLE)).filter(
    (el) => el.getClientRects().length > 0 && el.getAttribute('aria-hidden') !== 'true',
  );
}

function focusInitial() {
  const root = dialogEl.value;
  if (!root) return;
  const preferred = root.querySelector('[data-autofocus]');
  const target = preferred || getFocusable(root)[0] || root;
  if (target && typeof target.focus === 'function') {
    try {
      target.focus({ preventScroll: true });
    } catch {
      target.focus();
    }
  }
}

function lockBackground() {
  appRoot = document.getElementById('app');
  if (appRoot) appRoot.inert = true;
  if (!scrollLocked) {
    document.documentElement.classList.add('has-modal');
    scrollLocked = true;
  }
}

function unlockBackground() {
  if (appRoot) {
    appRoot.inert = false;
    appRoot = null;
  }
  if (scrollLocked) {
    document.documentElement.classList.remove('has-modal');
    scrollLocked = false;
  }
}

function restoreFocus() {
  const saved = lastFocused;
  lastFocused = null;
  if (
    saved &&
    saved.isConnected &&
    !saved.disabled &&
    typeof saved.focus === 'function' &&
    saved.getClientRects().length > 0
  ) {
    try {
      saved.focus({ preventScroll: true });
      return;
    } catch {
      /* 继续走回退 */
    }
  }
  const fallback = document.querySelector(props.fallbackSelector);
  if (fallback && typeof fallback.focus === 'function') {
    try {
      fallback.focus({ preventScroll: true });
    } catch {
      /* noop */
    }
  }
}

function onBackdrop() {
  if (props.busy) return;
  emit('close');
}

function onKeydown(event) {
  if (!props.open) return;
  if (event.key === 'Escape') {
    event.preventDefault();
    event.stopPropagation();
    if (props.busy) return;
    emit('close');
    return;
  }
  if (event.key !== 'Tab') return;
  const root = dialogEl.value;
  if (!root) return;
  const nodes = getFocusable(root);
  if (nodes.length === 0) {
    event.preventDefault();
    root.focus({ preventScroll: true });
    return;
  }
  const first = nodes[0];
  const last = nodes[nodes.length - 1];
  const active = document.activeElement;
  if (!root.contains(active) || active === root) {
    event.preventDefault();
    (event.shiftKey ? last : first).focus({ preventScroll: true });
    return;
  }
  if (event.shiftKey) {
    if (active === first) {
      event.preventDefault();
      last.focus({ preventScroll: true });
    }
  } else if (active === last) {
    event.preventDefault();
    first.focus({ preventScroll: true });
  }
}

function onFocusIn(event) {
  if (!props.open) return;
  const root = dialogEl.value;
  if (!root) return;
  const target = event.target;
  if (target instanceof Node && root.contains(target)) return;
  // 允许操作弹窗上方的 toast（例如关闭提示 / 重试），其余逃逸焦点拉回弹窗。
  if (target instanceof Element && target.closest('.toast-region')) return;
  focusInitial();
}

function teardown() {
  document.removeEventListener('keydown', onKeydown, true);
  document.removeEventListener('focusin', onFocusIn, true);
  if (focusTimer) {
    clearTimeout(focusTimer);
    focusTimer = null;
  }
}

watch(
  () => props.open,
  async (open) => {
    if (open) {
      lastFocused = document.activeElement instanceof HTMLElement ? document.activeElement : null;
      lockBackground();
      document.addEventListener('keydown', onKeydown, true);
      document.addEventListener('focusin', onFocusIn, true);
      await nextTick();
      if (!props.open) return;
      focusInitial();
      // 过渡 / 浏览器节流时再兜底一次；若用户已把焦点移入弹窗则不再打扰。
      if (focusTimer) clearTimeout(focusTimer);
      focusTimer = setTimeout(() => {
        focusTimer = null;
        if (!props.open) return;
        const root = dialogEl.value;
        if (root && !root.contains(document.activeElement)) focusInitial();
      }, 80);
    } else {
      teardown();
      unlockBackground();
      restoreFocus();
    }
  },
);

onBeforeUnmount(() => {
  teardown();
  unlockBackground();
});
</script>

<template>
  <Teleport to="body">
    <Transition name="modal">
      <div
        v-if="open"
        class="modal-layer"
        :data-busy="busy ? 'true' : 'false'"
        @click.self="onBackdrop"
      >
        <div
          ref="dialogEl"
          class="modal-panel"
          :class="panelClass"
          role="dialog"
          aria-modal="true"
          :aria-labelledby="labelledBy || undefined"
          :aria-describedby="describedBy || undefined"
          :data-testid="testId"
          :data-busy="busy ? 'true' : 'false'"
          tabindex="-1"
        >
          <slot />
        </div>
      </div>
    </Transition>
  </Teleport>
</template>
