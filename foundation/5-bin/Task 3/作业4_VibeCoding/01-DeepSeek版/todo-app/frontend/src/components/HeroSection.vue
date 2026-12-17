<script setup>
import { computed } from 'vue';
import { Sun } from 'lucide-vue-next';
import ProgressRing from './ProgressRing.vue';
import AddForm from './AddForm.vue';
import { useClock } from '../composables/useClock.js';
import { formatShortDate, greetingFor } from '../utils/format.js';

const props = defineProps({
  stats: { type: Object, required: true },
  statsLoading: { type: Boolean, default: false },
  statsReady: { type: Boolean, default: false },
  progress: { type: Number, default: 0 },
  submitAdd: { type: Function, required: true },
});

const now = useClock(60000);
const greeting = computed(() => greetingFor(now.value));
const shortDate = computed(() => formatShortDate(now.value));
</script>

<template>
  <section class="hero" aria-labelledby="hero-title">
    <div class="hero__decor" aria-hidden="true">
      <span class="hero__glow"></span>
      <span class="hero__orbit hero__orbit--a"></span>
      <span class="hero__orbit hero__orbit--b"></span>
      <span class="hero__sun"></span>
      <svg class="hero__spark hero__spark--a" viewBox="0 0 24 24" fill="none">
        <path d="M12 2l2 6.4L20.4 10 14 12l-2 6.4L10 12 3.6 10 10 8.4 12 2z" fill="#eab27e" />
      </svg>
      <svg class="hero__spark hero__spark--b" viewBox="0 0 24 24" fill="none">
        <path d="M12 2l1.7 5.2L19 9l-5.3 1.8L12 16l-1.7-5.2L5 9l5.3-1.8L12 2z" fill="#f7f1e2" />
      </svg>
      <svg class="hero__leaf" viewBox="0 0 160 120" fill="none">
        <path
          d="M8 108C34 84 52 54 54 18c26 14 40 40 42 66 14-18 30-32 52-40-4 34-22 56-52 62-28 6-58-2-88-18z"
          fill="currentColor"
          opacity=".5"
        />
        <path d="M18 102C48 78 78 52 100 22M58 86c10-12 22-20 38-24M66 68c22 4 38 16 48 34" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" opacity=".65" />
      </svg>
    </div>

    <div class="hero__inner">
      <div class="hero__top">
        <div class="hero__copy">
          <p class="hero__eyebrow">
            <Sun :size="14" aria-hidden="true" />
            <span>{{ greeting }} · {{ shortDate }}</span>
            <span class="hero__eyebrow-rule" aria-hidden="true"></span>
          </p>
          <h1 id="hero-title" class="hero__title">
            把今天想做的事，
            <br />
            <span class="hero__title-accent">
              一件件拾起。
              <svg class="hero__underline" viewBox="0 0 260 12" preserveAspectRatio="none" aria-hidden="true">
                <path d="M4 8C52 3 112 2 160 5c32 2 68 4 96 1" />
              </svg>
            </span>
          </h1>
          <p class="hero__sub">
            轻一点，慢一点。把心愿写下来，完成一件，就为自己点亮一格微光。
          </p>
        </div>

        <div class="hero__progress">
          <ProgressRing
            :percent="progress"
            :done="stats.done"
            :total="stats.total"
            :ready="statsReady"
          />
          <dl class="hero__stats" :class="{ 'is-pending': !statsReady }" aria-label="清单概览">
            <div class="hero-stat hero-stat--total">
              <dt><span class="hero-stat__dot" aria-hidden="true"></span>全部事项</dt>
              <dd data-testid="stat-total">{{ stats.total }}</dd>
            </div>
            <div class="hero-stat hero-stat--pending">
              <dt><span class="hero-stat__dot" aria-hidden="true"></span>待办</dt>
              <dd data-testid="stat-pending">{{ stats.pending }}</dd>
            </div>
            <div class="hero-stat hero-stat--done">
              <dt><span class="hero-stat__dot" aria-hidden="true"></span>已完成</dt>
              <dd data-testid="stat-done">{{ stats.done }}</dd>
            </div>
          </dl>
        </div>
      </div>

      <AddForm :submit-add="submitAdd" />
    </div>
  </section>
</template>

<style scoped>
.hero {
  --focus-ring: #f6c99f;
  position: relative;
  isolation: isolate;
  overflow: hidden;
  border-radius: 32px;
  padding: clamp(26px, 3.6vw, 46px) clamp(22px, 3.8vw, 50px) clamp(20px, 2.6vw, 30px);
  color: var(--cream);
  background:
    radial-gradient(110% 130% at 88% 2%, #356b58 0%, #235243 34%, #183f34 62%, #11332a 100%);
  box-shadow:
    0 1px 0 rgba(255, 255, 255, 0.12) inset,
    0 34px 70px -44px rgba(15, 42, 34, 0.85),
    0 2px 0 rgba(255, 255, 255, 0.04);
}

.hero::before {
  content: '';
  position: absolute;
  inset: 0;
  z-index: -1;
  background-image: url('../assets/paper-noise.svg');
  background-size: 180px 180px;
  opacity: 0.5;
  mix-blend-mode: overlay;
  pointer-events: none;
}

.hero::after {
  content: '';
  position: absolute;
  z-index: -1;
  left: -140px;
  bottom: -220px;
  width: 520px;
  height: 520px;
  border-radius: 50%;
  background: radial-gradient(circle, rgba(233, 153, 95, 0.2), transparent 66%);
  pointer-events: none;
}

.hero__decor {
  position: absolute;
  inset: 0;
  z-index: -1;
  pointer-events: none;
  color: #f7f1e2;
}

.hero__glow {
  position: absolute;
  right: -60px;
  top: -120px;
  width: 420px;
  height: 420px;
  border-radius: 50%;
  background: radial-gradient(circle at 50% 50%, rgba(238, 168, 112, 0.34), transparent 62%);
  filter: blur(6px);
}

.hero__orbit {
  position: absolute;
  border-radius: 50%;
  border: 1px solid rgba(247, 241, 226, 0.13);
}

.hero__orbit--a {
  width: 380px;
  height: 380px;
  right: -96px;
  top: -128px;
}

.hero__orbit--b {
  width: 540px;
  height: 540px;
  right: -178px;
  top: -208px;
  border-color: rgba(247, 241, 226, 0.07);
}

.hero__sun {
  position: absolute;
  right: clamp(54px, 9vw, 122px);
  top: clamp(26px, 4vw, 54px);
  width: 54px;
  height: 54px;
  border-radius: 50%;
  background: linear-gradient(140deg, #f7c592, #dd8150);
  box-shadow:
    0 0 0 12px rgba(233, 153, 95, 0.1),
    0 0 60px rgba(233, 153, 95, 0.42);
  animation: sun-breathe 7s ease-in-out infinite;
}

.hero__spark {
  position: absolute;
  opacity: 0.8;
}

.hero__spark--a {
  width: 20px;
  height: 20px;
  top: 24%;
  right: 30%;
  animation: drift 9s ease-in-out infinite;
}

.hero__spark--b {
  width: 13px;
  height: 13px;
  top: 12%;
  left: 47%;
  opacity: 0.5;
  animation: drift 11s ease-in-out infinite reverse;
}

.hero__leaf {
  position: absolute;
  right: 2%;
  bottom: 12%;
  width: clamp(120px, 16vw, 190px);
  height: auto;
  color: #9fc0ad;
  opacity: 0.2;
  transform: rotate(-6deg);
}

.hero__inner {
  position: relative;
  z-index: 1;
}

.hero__top {
  display: grid;
  grid-template-columns: minmax(0, 1fr) auto;
  align-items: center;
  gap: clamp(22px, 4vw, 56px);
}

.hero__copy {
  min-width: 0;
}

.hero__eyebrow {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  margin: 0 0 clamp(14px, 2vw, 22px);
  font-size: 12px;
  font-weight: 600;
  letter-spacing: 0.18em;
  color: #f0c9a4;
}

.hero__eyebrow svg {
  color: #eab27e;
}

.hero__eyebrow-rule {
  width: 34px;
  height: 1px;
  background: linear-gradient(90deg, rgba(240, 201, 164, 0.7), transparent);
  margin-left: 2px;
}

.hero__title {
  margin: 0;
  font-family: var(--font-serif);
  font-size: clamp(2.05rem, 4.3vw, 3.42rem);
  font-weight: 700;
  line-height: 1.22;
  letter-spacing: 0.015em;
  color: #fbf7ec;
  text-wrap: balance;
}

.hero__title-accent {
  position: relative;
  display: inline-block;
  color: #f4c9a2;
  white-space: nowrap;
  padding-bottom: 4px;
}

.hero__underline {
  position: absolute;
  left: 2%;
  bottom: -3px;
  width: 96%;
  height: 10px;
  overflow: visible;
}

.hero__underline path {
  fill: none;
  stroke: #e9995f;
  stroke-width: 3.2;
  stroke-linecap: round;
  opacity: 0.85;
}

.hero__sub {
  max-width: 32em;
  margin: clamp(14px, 2vw, 20px) 0 0;
  font-size: clamp(13.5px, 1.25vw, 15px);
  line-height: 1.95;
  letter-spacing: 0.03em;
  color: rgba(247, 241, 226, 0.74);
}

.hero__progress {
  display: flex;
  align-items: center;
  gap: clamp(16px, 2.2vw, 28px);
}

.hero__stats {
  display: flex;
  flex-direction: column;
  gap: 2px;
  margin: 0;
  padding: 14px 18px;
  min-width: 156px;
  border-radius: 18px;
  background: rgba(8, 28, 22, 0.32);
  border: 1px solid rgba(247, 241, 226, 0.11);
  box-shadow: 0 1px 0 rgba(255, 255, 255, 0.06) inset;
  backdrop-filter: blur(5px);
}

.hero-stat {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 20px;
  padding: 5px 0;
}

.hero-stat + .hero-stat {
  border-top: 1px dashed rgba(247, 241, 226, 0.1);
}

.hero-stat dt {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  font-size: 11.5px;
  font-weight: 500;
  letter-spacing: 0.1em;
  color: rgba(247, 241, 226, 0.68);
  white-space: nowrap;
}

.hero-stat__dot {
  width: 6px;
  height: 6px;
  border-radius: 50%;
  flex: none;
}

.hero-stat--total .hero-stat__dot {
  background: #f7f1e2;
}

.hero-stat--pending .hero-stat__dot {
  background: #eab27e;
}

.hero-stat--done .hero-stat__dot {
  background: #9fc0ad;
}

.hero-stat dd {
  margin: 0;
  font-family: var(--font-latin);
  font-size: 25px;
  font-weight: 600;
  line-height: 1;
  letter-spacing: 0.01em;
  color: #fbf7ec;
  font-variant-numeric: tabular-nums;
  transition: color 0.2s ease;
}

.hero__stats.is-pending dd {
  color: rgba(247, 241, 226, 0.45);
}

@keyframes sun-breathe {
  0%,
  100% {
    transform: translateY(0) scale(1);
    box-shadow:
      0 0 0 12px rgba(233, 153, 95, 0.1),
      0 0 60px rgba(233, 153, 95, 0.42);
  }
  50% {
    transform: translateY(-4px) scale(1.03);
    box-shadow:
      0 0 0 16px rgba(233, 153, 95, 0.08),
      0 0 72px rgba(233, 153, 95, 0.48);
  }
}

@keyframes drift {
  0%,
  100% {
    transform: translate3d(0, 0, 0) rotate(0deg);
  }
  50% {
    transform: translate3d(4px, -8px, 0) rotate(10deg);
  }
}

@media (max-width: 1080px) and (min-width: 981px) {
  .hero__stats {
    min-width: 138px;
    padding: 12px 14px;
  }

  .hero-stat dd {
    font-size: 22px;
  }
}

@media (max-width: 900px) {
  .hero {
    border-radius: 28px;
  }

  .hero__top {
    grid-template-columns: minmax(0, 1fr);
    gap: 22px;
  }

  .hero__progress {
    justify-content: flex-start;
  }
}

@media (max-width: 640px) {
  .hero {
    border-radius: 24px;
    padding: 24px 16px 16px;
  }

  .hero__eyebrow {
    font-size: 11px;
    letter-spacing: 0.14em;
    margin-bottom: 12px;
  }

  .hero__title {
    font-size: clamp(1.95rem, 9.4vw, 2.6rem);
    line-height: 1.24;
  }

  .hero__sub {
    font-size: 13px;
    line-height: 1.85;
    margin-top: 12px;
  }

  .hero__top {
    gap: 18px;
  }

  .hero__progress {
    justify-content: space-between;
    gap: 14px;
    padding: 12px 14px;
    border-radius: 20px;
    background: rgba(8, 28, 22, 0.26);
    border: 1px solid rgba(247, 241, 226, 0.1);
  }

  .hero__stats {
    flex: 1;
    min-width: 0;
    padding: 2px 2px 2px 4px;
    background: transparent;
    border: none;
    box-shadow: none;
    backdrop-filter: none;
    gap: 0;
  }

  .hero-stat {
    padding: 7px 0;
    gap: 12px;
  }

  .hero-stat dd {
    font-size: 22px;
  }

  .hero__sun {
    right: 34px;
    top: 22px;
    width: 40px;
    height: 40px;
  }

  .hero__spark--b {
    display: none;
  }

  .hero__leaf {
    right: -8px;
    bottom: 24%;
    width: 110px;
    opacity: 0.14;
  }
}

@media (max-width: 360px) {
  .hero__progress {
    padding: 10px;
    gap: 10px;
  }

  .hero-stat {
    gap: 8px;
  }

  .hero-stat dt {
    font-size: 10.5px;
    letter-spacing: 0.05em;
  }
}
</style>
