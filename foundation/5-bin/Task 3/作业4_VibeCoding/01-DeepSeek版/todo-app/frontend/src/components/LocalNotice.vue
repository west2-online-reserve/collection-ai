<script setup>
import { Leaf, ShieldCheck } from 'lucide-vue-next';
</script>

<template>
  <aside class="notice-card" aria-labelledby="notice-heading" data-testid="local-notice">
    <div class="notice-card__top">
      <span class="notice-card__icon" aria-hidden="true">
        <ShieldCheck :size="20" :stroke-width="1.8" />
      </span>
      <span class="notice-card__kicker">LOCAL ONLY</span>
      <Leaf class="notice-card__leaf" :size="16" aria-hidden="true" />
    </div>
    <h2 id="notice-heading" class="notice-card__title">数据仅存本机</h2>
    <p class="notice-card__text">
      清单保存在这台设备的本机数据库中，不会上传云端，也无需登录账号。
      删除后事项将不再显示于页面，请安心记录，也记得定期整理。
    </p>
    <div class="notice-card__rule" aria-hidden="true"></div>
    <p class="notice-card__foot">拾光清单 · 只与此刻的你有关</p>
  </aside>
</template>

<style scoped>
.notice-card {
  position: relative;
  overflow: hidden;
  padding: 20px 18px 18px;
  border-radius: var(--radius-md);
  color: var(--cream);
  background:
    radial-gradient(120% 110% at 100% 0%, rgba(233, 153, 95, 0.28), transparent 55%),
    linear-gradient(150deg, #21503f 0%, #173f34 52%, #11332a 100%);
  border: 1px solid rgba(247, 241, 226, 0.1);
  box-shadow:
    0 1px 0 rgba(255, 255, 255, 0.1) inset,
    0 24px 40px -30px rgba(15, 42, 34, 0.85);
}

.notice-card::after {
  content: '';
  position: absolute;
  right: -46px;
  bottom: -58px;
  width: 150px;
  height: 150px;
  border-radius: 50%;
  border: 1px solid rgba(247, 241, 226, 0.1);
  box-shadow:
    0 0 0 22px rgba(247, 241, 226, 0.035),
    0 0 0 46px rgba(247, 241, 226, 0.02);
  pointer-events: none;
}

.notice-card__top {
  display: flex;
  align-items: center;
  gap: 8px;
}

.notice-card__icon {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 34px;
  height: 34px;
  border-radius: 11px;
  background: rgba(247, 241, 226, 0.1);
  color: #f4c9a2;
  border: 1px solid rgba(247, 241, 226, 0.12);
  flex: none;
}

.notice-card__kicker {
  font-size: 9.5px;
  font-weight: 700;
  letter-spacing: 0.26em;
  color: rgba(247, 241, 226, 0.58);
}

.notice-card__leaf {
  margin-left: auto;
  color: rgba(244, 201, 162, 0.7);
  flex: none;
}

.notice-card__title {
  margin: 14px 0 0;
  font-family: var(--font-serif);
  font-size: 19px;
  font-weight: 700;
  letter-spacing: 0.08em;
  color: #fbf7ec;
}

.notice-card__text {
  margin: 9px 0 0;
  font-size: 11.5px;
  line-height: 1.9;
  letter-spacing: 0.025em;
  color: rgba(247, 241, 226, 0.68);
}

.notice-card__rule {
  width: 28px;
  height: 1px;
  margin: 14px 0 10px;
  background: rgba(233, 153, 95, 0.65);
}

.notice-card__foot {
  margin: 0;
  font-family: var(--font-serif);
  font-size: 11px;
  letter-spacing: 0.12em;
  color: rgba(244, 201, 162, 0.72);
}
</style>
