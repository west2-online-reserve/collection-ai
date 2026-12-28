# 开源之夏 2026

[单页示例](projects.py) · [类型定义与接口](projects_typed.py) · [批量采集](collect_projects.py) · 经典模式采集记录共 104 条

在本目录运行。前两条命令安装依赖并进行离线自测。最后一条访问项目列表与详情，输出路径须为新文件。

```sh
python -m pip install requests
python collect_projects.py
python collect_projects.py --live --output new.csv
```

按项目编号去重，保存项目名、难度、技术领域标签、项目简述、项目产出要求。只覆盖经典模式，未下载申请书 PDF。
