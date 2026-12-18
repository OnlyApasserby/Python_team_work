from core import CoffeeSalesDataset
from analysis import features,stats
from visualization import charts
import pandas as pd
from pathlib import Path
import os
PATH = Path("data/dirty_cafe_sales.csv")
PATH_OUTPUT = Path("output/cleaned_cafe_sales.csv")
def print_report(report: dict) -> None:
    """分层打印清洗报告：概览 → 列级明细 → 校验结果。"""
    print("\n" + "=" * 60)
    print("清洗概览")
    print("=" * 60)
    for key in ("source", "encoding", "raw_rows", "clean_rows",
                "deleted_rows", "duplicates_removed"):
        if key in report:
            print(f"  {key:<20}: {report[key]}")

    for section, title in (("columns", "列级明细"), ("validations", "校验结果")):
        data = report.get(section)
        if not data:
            continue
        print("\n" + "-" * 60)
        print(title)
        print("-" * 60)
        try:                       
            print(pd.DataFrame(data).T.to_string())
        except Exception:          
            for k, v in data.items():
                print(f"  {k}: {v}")
    print("=" * 60 + "\n")
def main():    
    while True:
        command = input("请输入命令：").strip()
        try:
            if command == "import":
                path = input("请输入文件路径，留空为默认：dirty_cafe_sale.csv:").strip()
                if path == "":
                    df = CoffeeSalesDataset.load(PATH)
                else:
                    df = CoffeeSalesDataset.load(path)
                print("已导入，注意：重复的有效操作仅保留最后一次")
                continue
            if command == "clean":
                cleaned, report = df.clean()
                print_report(report)
                print("已完成清洗")
                continue
            if command == "analysis":
                print("未接入功能，请稍后")
                continue
            if command == "chart":
                print("未接入功能，请稍后")
                continue
            else:
                print('请输入有效命令,可用命令: import , clean , analysis ,chart')
                continue
        except FileNotFoundError:
            print("请输入有效路径")
            continue
        except Exception:
            print("必须先运行import")



if __name__=="__main__":
    print("这是一个简单的数据清洗和统计分析工具包\n")
    print("你可以输入以下的命令来获取一些有用的结果\n")
    print("可用命令: import , clean , analysis ,chart")
    main()