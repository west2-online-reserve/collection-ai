<script setup>
import { Eraser, Plus } from 'lucide-vue-next';

const props = defineProps({
  /** 'initial'：一条事项都没有；'filtered'：有事项但当前筛选无结果 */
  kind: { type: String, default: 'initial' },
});

const emit = defineEmits(['clear-filters', 'focus-add']);
</script>

<template>
  <div
    class="empty-state"
    :class="`empty-state--${kind}`"
    data-testid="empty-state"
    :data-empty-kind="kind"
  >
    <div class="empty-art" aria-hidden="true">
      <svg v-if="kind === 'initial'" class="empty-art__svg" viewBox="0 0 240 164" fill="none">
        <ellipse cx="120" cy="148" rx="82" ry="9" fill="#e7dcc6" opacity=".7" />
        <circle cx="176" cy="42" r="30" fill="#f4d3b2" opacity=".45" />
        <circle cx="176" cy="42" r="17" fill="#e9995f" opacity=".9" />
        <g class="empty-art__float">
          <rect x="63" y="42" width="108" height="98" rx="12" fill="#fffdf8" stroke="#1f4a3e" stroke-width="2.4" />
          <path d="M63 54c0-6.6 5.4-12 12-12h84c6.6 0 12 5.4 12 12v10c-23 9-44 8-54 2-10 6-31 7-54-2V54z" fill="#1f4a3e" opacity=".08" />
          <rect x="81" y="74" width="72" height="6" rx="3" fill="#cabd9f" />
          <rect x="81" y="90" width="52" height="6" rx="3" fill="#e5dcc9" />
          <rect x="81" y="106" width="62" height="6" rx="3" fill="#e5dcc9" />
          <rect x="81" y="122" width="36" height="6" rx="3" fill="#e5dcc9" />
          <path d="M63 55c18 7 36 7 49 0v11c-14 7-33 6-49-2V55z" fill="#e9995f" opacity=".55" />
          <path d="M186 99c8-10 20-14 30-12-4 12-13 20-26 21" fill="#b7cdb1" stroke="#2f5a44" stroke-width="2" stroke-linejoin="round" />
          <path d="M188 111c9-8 18-12 27-14" stroke="#2f5a44" stroke-width="2" stroke-linecap="round" />
          <circle cx="53" cy="58" r="4.2" fill="#e9995f" />
          <path d="M50 41l2.2 5.2 5.2 2.2-5.2 2.2L50 56l-2.2-5.4-5.2-2.2 5.2-2.2L50 41z" fill="#eab27e" />
        </g>
        <circle cx="200" cy="120" r="2.2" fill="#cbbf9f" />
        <path d="M34 100l1.6 3.8 3.8 1.6-3.8 1.6L34 111l-1.6-4-3.8-1.6 3.8-1.6L34 100z" fill="#cbbf9f" />
      </svg>

      <svg v-else class="empty-art__svg" viewBox="0 0 240 164" fill="none">
        <ellipse cx="120" cy="148" rx="82" ry="9" fill="#e7dcc6" opacity=".7" />
        <circle cx="120" cy="78" r="62" fill="#f2ead9" opacity=".75" />
        <g class="empty-art__float">
          <rect x="62" y="36" width="98" height="94" rx="11" fill="#fffdf8" stroke="#1f4a3e" stroke-width="2.4" />
          <rect x="79" y="58" width="56" height="6" rx="3" fill="#cabd9f" />
          <rect x="79" y="74" width="44" height="6" rx="3" fill="#e5dcc9" />
          <rect x="79" y="90" width="52" height="6" rx="3" fill="#e5dcc9" />
          <rect x="79" y="106" width="30" height="6" rx="3" fill="#e5dcc9" />
          <circle cx="147" cy="96" r="30" fill="#fbf7ed" stroke="#b5673f" stroke-width="3.6" />
          <path d="M136 94c4-7 12-9 19-6" stroke="#e9995f" stroke-width="3" stroke-linecap="round" />
          <path d="M139 100c1.6 5 6 8 11 8" stroke="#cfc3ab" stroke-width="3" stroke-linecap="round" />
          <path d="M170 119l21 20" stroke="#b5673f" stroke-width="6" stroke-linecap="round" />
          <path d="M40 58l2.4 5.6 5.6 2.4-5.6 2.4L40 74l-2.4-5.6-5.6-2.4 5.6-2.4L40 58z" fill="#eab27e" />
          <circle cx="203" cy="56" r="4" fill="#b7cdb1" />
          <path d="M199 130c6-8 14-11 22-10-2 9-8 14-18 16" fill="#b7cdb1" stroke="#2f5a44" stroke-width="2" stroke-linejoin="round" />
        </g>
        <circle cx="42" cy="118" r="2.4" fill="#cbbf9f" />
        <circle cx="206" cy="98" r="2" fill="#cbbf9f" />
      </svg>
    </div>

    <template v-if="kind === 'initial'">
      <p class="eyebrow empty-state__eyebrow">
        <span class="eyebrow__line" aria-hidden="true"></span>
        A FRESH PAGE
      </p>
      <h3 class="empty-state__title">还没有事项，写下第一件想做的事吧</h3>
      <p class="empty-state__text">
        不用很宏大，哪怕只是「读十页书」「给花浇水」。把想做的事轻轻记下来，完成一件，就为自己点亮一格微光。
      </p>
      <button
        type="button"
        class="btn btn--primary empty-state__action"
        data-testid="empty-add"
        @click="emit('focus-add')"
      >
        <Plus :size="16" aria-hidden="true" />
        写下第一件事
      </button>
    </template>

    <template v-else>
      <p class="eyebrow empty-state__eyebrow">
        <span class="eyebrow__line" aria-hidden="true"></span>
        NO MATCHES
      </p>
      <h3 class="empty-state__title">没有找到符合条件的事项</h3>
      <p class="empty-state__text">
        当前的状态、标签或关键词组合暂时没有匹配结果。换个关键词，或清除筛选看看全部清单。
      </p>
      <button
        type="button"
        class="btn btn--primary empty-state__action"
        data-testid="clear-filters"
        @click="emit('clear-filters')"
      >
        <Eraser :size="15" aria-hidden="true" />
        清除筛选
      </button>
    </template>
  </div>
</template>

<style scoped>
.empty-state {
  display: flex;
  flex-direction: column;
  align-items: center;
  text-align: center;
  padding: 12px 16px 26px;
  animation: empty-in 0.32s ease both;
}

.empty-art {
  width: min(230px, 78%);
  margin-bottom: 8px;
}

.empty-art__svg {
  display: block;
  width: 100%;
  height: auto;
  overflow: visible;
}

.empty-art__float {
  animation: float-art 6.5s ease-in-out infinite;
  transform-origin: 120px 100px;
}

.empty-state__eyebrow {
  margin: 4px 0 9px;
  color: var(--clay);
}

.empty-state__title {
  margin: 0;
  font-family: var(--font-serif);
  font-size: 21px;
  font-weight: 700;
  letter-spacing: 0.04em;
  line-height: 1.5;
  color: var(--forest);
  text-wrap: balance;
}

.empty-state__text {
  max-width: 34em;
  margin: 10px 0 0;
  font-size: 12.5px;
  line-height: 1.9;
  letter-spacing: 0.025em;
  color: var(--ink-mute);
}

.empty-state__action {
  margin-top: 18px;
  min-height: 42px;
  padding: 0 20px;
}

@keyframes float-art {
  0%,
  100% {
    transform: translateY(0);
  }
  50% {
    transform: translateY(-5px);
  }
}

@keyframes empty-in {
  from {
    opacity: 0;
    transform: translateY(6px);
  }
  to {
    opacity: 1;
    transform: translateY(0);
  }
}

@media (max-width: 520px) {
  .empty-state {
    padding: 8px 4px 18px;
  }

  .empty-art {
    width: min(200px, 72%);
  }

  .empty-state__title {
    font-size: 18px;
  }

  .empty-state__text {
    font-size: 12px;
    line-height: 1.85;
  }
}
</style>
