<script setup>
import { computed } from 'vue';
import { CalendarDays, Leaf } from 'lucide-vue-next';
import BrandMark from './BrandMark.vue';
import { useClock } from '../composables/useClock.js';
import { formatFullDate, formatShortDate, isoLocalDate } from '../utils/format.js';

const now = useClock(30000);
const fullDate = computed(() => formatFullDate(now.value));
const shortDate = computed(() => formatShortDate(now.value));
const machineDate = computed(() => isoLocalDate(now.value));
</script>

<template>
  <header class="masthead">
    <div class="brand">
      <BrandMark class="brand__mark" />
      <div class="brand__text">
        <span class="brand__name">拾光清单</span>
        <span class="brand__latin">SHIGUANG · DAILY NOTES</span>
      </div>
    </div>

    <div class="masthead__side">
      <span class="masthead__motto">
        <Leaf :size="13" aria-hidden="true" />
        把日子过成喜欢的样子
      </span>
      <time class="date-pill" :datetime="machineDate" :aria-label="`今天是 ${fullDate}`">
        <CalendarDays :size="15" aria-hidden="true" />
        <span class="date-pill__full">{{ fullDate }}</span>
        <span class="date-pill__short" aria-hidden="true">{{ shortDate }}</span>
      </time>
    </div>
  </header>
</template>

<style scoped>
.masthead {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 18px;
  padding: 4px 4px 22px;
}

.brand {
  display: inline-flex;
  align-items: center;
  gap: 12px;
  min-width: 0;
}

.brand__mark {
  width: 46px;
  height: 46px;
  flex: none;
  filter: drop-shadow(0 10px 16px rgba(23, 63, 52, 0.28));
}

.brand__text {
  display: flex;
  flex-direction: column;
  gap: 3px;
  min-width: 0;
}

.brand__name {
  font-family: var(--font-serif);
  font-size: 25px;
  font-weight: 700;
  letter-spacing: 0.14em;
  line-height: 1.1;
  color: var(--forest);
  white-space: nowrap;
}

.brand__latin {
  font-family: var(--font-sans);
  font-size: 9px;
  font-weight: 700;
  letter-spacing: 0.28em;
  color: var(--ink-mute);
  white-space: nowrap;
}

.masthead__side {
  display: flex;
  align-items: center;
  gap: 18px;
  min-width: 0;
}

.masthead__motto {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 12px;
  letter-spacing: 0.06em;
  color: var(--ink-soft);
  white-space: nowrap;
}

.masthead__motto svg {
  color: var(--clay);
}

.date-pill {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  padding: 9px 14px;
  border-radius: 999px;
  background: rgba(255, 253, 248, 0.72);
  border: 1px solid rgba(206, 193, 170, 0.72);
  box-shadow: 0 8px 20px -18px rgba(58, 44, 22, 0.5);
  font-size: 12.5px;
  font-weight: 600;
  letter-spacing: 0.03em;
  color: var(--forest);
  white-space: nowrap;
  font-variant-numeric: tabular-nums;
}

.date-pill svg {
  color: var(--clay);
  flex: none;
}

.date-pill__short {
  display: none;
}

@media (max-width: 860px) {
  .masthead__motto {
    display: none;
  }
}

@media (max-width: 520px) {
  .masthead {
    padding-bottom: 16px;
    gap: 10px;
  }

  .brand {
    gap: 9px;
  }

  .brand__mark {
    width: 40px;
    height: 40px;
  }

  .brand__name {
    font-size: 21px;
    letter-spacing: 0.1em;
  }

  .brand__latin {
    display: none;
  }

  .date-pill {
    padding: 8px 11px;
    font-size: 11.5px;
    gap: 6px;
  }

  .date-pill__full {
    display: none;
  }

  .date-pill__short {
    display: inline;
  }
}
</style>
