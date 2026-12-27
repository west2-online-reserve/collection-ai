/* Shared presentation helpers. */
(function () {
  "use strict";

  var KNOWN_COLORS = {
    "学习": ["#3f6147", "#e3ebdd"],
    "生活": ["#a25d34", "#f5e5d7"],
    "紧急": ["#a83c2d", "#f8ded8"],
    "工作": ["#3e5c76", "#e0e9f0"],
    "阅读": ["#635486", "#e9e3f2"],
    "运动": ["#356d66", "#dceeea"],
    "临时": ["#65665e", "#ebeae1"]
  };

  function hash(text) {
    var value = 0;
    for (var i = 0; i < text.length; i += 1) {
      value = (value * 31 + text.charCodeAt(i)) % 360;
    }
    return value;
  }

  function tagStyle(name) {
    var known = KNOWN_COLORS[name];
    if (known) {
      return { "--tag-fg": known[0], "--tag-bg": known[1] };
    }
    var hue = hash(name);
    return {
      "--tag-fg": "hsl(" + hue + ", 28%, 32%)",
      "--tag-bg": "hsl(" + hue + ", 32%, 91%)"
    };
  }

  function pad(value) {
    return String(value).padStart(2, "0");
  }

  function formatDate(iso) {
    if (!iso) return "";
    var date = new Date(iso);
    if (Number.isNaN(date.getTime())) return "";
    var now = new Date();
    var sameDay =
      date.getFullYear() === now.getFullYear() &&
      date.getMonth() === now.getMonth() &&
      date.getDate() === now.getDate();
    var yesterday = new Date(now);
    yesterday.setDate(now.getDate() - 1);
    var isYesterday =
      date.getFullYear() === yesterday.getFullYear() &&
      date.getMonth() === yesterday.getMonth() &&
      date.getDate() === yesterday.getDate();

    if (sameDay) return "今天 " + pad(date.getHours()) + ":" + pad(date.getMinutes());
    if (isYesterday) return "昨天 " + pad(date.getHours()) + ":" + pad(date.getMinutes());
    if (date.getFullYear() === now.getFullYear()) {
      return date.getMonth() + 1 + "月" + date.getDate() + "日";
    }
    return date.getFullYear() + "年" + (date.getMonth() + 1) + "月" + date.getDate() + "日";
  }

  function normalizeTag(raw) {
    return String(raw || "")
      .trim()
      .replace(/^#+/, "")
      .trim();
  }

  function addTagTo(list, raw) {
    var tag = normalizeTag(raw);
    if (!tag) return { tags: list, error: "" };
    if (tag.length > 20) return { tags: list, error: "单个标签最多 20 个字符" };
    if (list.length >= 8) return { tags: list, error: "最多添加 8 个标签" };
    var exists = list.some(function (item) {
      return item.toLowerCase() === tag.toLowerCase();
    });
    if (exists) return { tags: list, error: "" };
    return { tags: list.concat(tag), error: "" };
  }

  window.TodoUtils = {
    tagStyle: tagStyle,
    formatDate: formatDate,
    normalizeTag: normalizeTag,
    addTagTo: addTagTo
  };
})();
