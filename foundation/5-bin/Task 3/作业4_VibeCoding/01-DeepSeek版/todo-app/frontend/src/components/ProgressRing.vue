<script setup>
import { computed } from 'vue';

const props = defineProps({
  percent: { type: Number, default: 0 },
  done: { type: Number, default: 0 },
  total: { type: Number, default: 0 },
  ready: { type: Boolean, default: false },
});

const RADIUS = 56;
const CIRC = 2 * Math.PI * RADIUS;
const clamped = computed(() => Math.max(0, Math.min(100, Number(props.percent) || 0)));
const offset = computed(() => CIRC * (1 - clamped.value / 100));
const label = computed(
  () => `完成进度：已完成 ${props.done} 项，共 ${props.total} 项，完成度 ${clamped.value}%`,
);
</script>

<template>
  <div
    class="ring"
    :class="{ 'is-pending': !ready }"
    role="progressbar"
    aria-label="完成进度"
    aria-valuemin="0"
    aria-valuemax="100"
    :aria-valuenow="clamped"
    :aria-valuetext="label"
    data-testid="progress-ring"
  >
    <svg class="ring__svg" viewBox="0 0 140 140" aria-hidden="true" focusable="false">
      <defs>
        <linearGradient id="ring-gradient" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stop-color="#f7cd9f" />
          <stop offset="100%" stop-color="#e38953" />
        </linearGradient>
      </defs>
      <circle cx="70" cy="70" :r="RADIUS" class="ring__track" />
      <circle
        cx="70"
        cy="70"
        :r="RADIUS"
        class="ring__bar"
        :stroke-dasharray="CIRC"
        :stroke-dashoffset="offset"
      />
    </svg>
    <div class="ring__center">
      <span class="ring__value" data-testid="progress-percent">
        {{ clamped }}<small>%</small>
      </span>
      <span class="ring__caption">{{ total > 0 ? '完成度' : '待开启' }}</span>
    </div>
  </div>
</template>

<style scoped>
.ring {
  position: relative;
  width: 158px;
  height: 158px;
  flex: none;
  border-radius: 50%;
  display: grid;
  place-items: center;
  background:
    radial-gradient(circle at 50% 46%, rgba(255, 250, 238, 0.1), rgba(255, 250, 238, 0.02) 62%, transparent 70%);
  box-shadow:
    inset 0 0 0 1px rgba(247, 241, 226, 0.12),
    0 24px 50px -34px rgba(0, 0, 0, 0.7);
}

.ring__svg {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  transform: rotate(-90deg);
}

.ring__track {
  fill: none;
  stroke: rgba(247, 241, 226, 0.15);
  stroke-width: 8;
}

.ring__bar {
  fill: none;
  stroke: url(#ring-gradient);
  stroke-width: 9;
  stroke-linecap: round;
  transition: stroke-dashoffset 0.8s cubic-bezier(0.22, 0.8, 0.24, 1);
  filter: drop-shadow(0 0 8px rgba(233, 153, 95, 0.35));
}

.ring.is-pending .ring__bar {
  opacity: 0.35;
}

.ring__center {
  position: relative;
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 3px;
  color: var(--cream);
}

.ring__value {
  font-family: var(--font-latin);
  font-size: 39px;
  font-weight: 600;
  line-height: 1;
  letter-spacing: -0.01em;
  font-variant-numeric: tabular-nums;
  color: #faf5e8;
}

.ring__value small {
  font-size: 16px;
  font-weight: 500;
  margin-left: 2px;
  color: rgba(247, 241, 226, 0.7);
}

.ring__caption {
  font-size: 10.5px;
  font-weight: 600;
  letter-spacing: 0.24em;
  color: rgba(247, 241, 226, 0.62);
  padding-left: 0.24em;
}

@media (max-width: 1080px) and (min-width: 981px) {
  .ring {
    width: 134px;
    height: 134px;
  }

  .ring__value {
    font-size: 32px;
  }
}

@media (max-width: 640px) {
  .ring {
    width: 122px;
    height: 122px;
  }

  .ring__value {
    font-size: 30px;
  }

  .ring__caption {
    font-size: 9.5px;
    letter-spacing: 0.18em;
  }
}

@media (max-width: 360px) {
  .ring {
    width: 106px;
    height: 106px;
  }

  .ring__value {
    font-size: 26px;
  }
}
</style>
