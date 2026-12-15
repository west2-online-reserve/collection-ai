import pandas as pd
import matplotlib.pyplot as plt

ds = pd.read_csv('教务处通知汇总.csv')
# 洗数据，把原来带方括号和单引号的数据清理掉
def clean_author(x):
    x = str(x)
    x = x.replace('[','').replace(']','').replace("'",'').strip()
    return x

ds['通知人'] = ds['通知人'].apply(clean_author)
author = ds['通知人'].value_counts()
proportion = author / len(ds) * 100

summary = pd.DataFrame(
    {
        '发布数量': author,
        '占比(%)': proportion,
    }
)
print(summary)

# na 用于防止空数据报错
target_title = ds['标题'].str.contains('课程调整', na=False)
course_csv = ds[target_title]
if not course_csv.empty:
    course_csv.to_csv('课程调整通知.csv', index=False,encoding='utf-8-sig')
    print('导出成功!')

def clean_delivery_date(x):
    x = str(x)
    x = x.replace('发布时间：','')
    return x

ds['发布日期'] = ds['发布日期'].apply(clean_delivery_date)
ds['发布日期'] = pd.to_datetime(ds['发布日期'], errors='coerce')
delivery_date = ds['发布日期'].dt.to_period('M').value_counts().sort_index()
density_date = delivery_date[delivery_date >= 15]
print(density_date)
delivery_date.plot(kind='line',marker='o',title='各月份通知数量发布趋势',figsize=(12,5))
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
plt.xlabel('年-月')
plt.ylabel('通知数量')
plt.grid(True)
plt.show()
print('以每月 15 条为基准，则发布密集期分布在每学期的开学和结束，以及部分假期密集月')


# 获取附件主要发表者以及发表的主要相关词
import jieba
from collections import Counter
have_attach = ds[ds['附件'].notnull()]
highest_author = have_attach['通知人'].value_counts().idxmax()
print('附件主要发表者: ',highest_author)
author_articles = have_attach[have_attach['通知人'] == highest_author]
title = ''.join(ds['标题'].dropna().astype(str))

words = jieba.lcut(title)
stop_words = {'我们', '你们', '他们', '以及', '进行', '关于', '通知', '工作', '要求', '各学院', '学院', '相关', '请',
              '的', '了', '和', '在', '是', '为', '有', '与', '及', '等', '对', '将', '于', '也', '就', '都', '而',
              '被', '把', '从', '到', '上', '下', '中','学期','学年','福州大学','第一','第二'}

high_frequency_words = [
    w for w in words if len(w) >= 4 and not w.isdigit() and w not in stop_words
]
word_counts = Counter(high_frequency_words)

for word, count in word_counts.most_common(20):
    print(f'{word}, 频次: {count}')
for word, count in word_counts.most_common(0):
    print('主要发表内容')
    print(f'{word}, 频次: {count}')