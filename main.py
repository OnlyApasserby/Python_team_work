from core import (clean_rules,coffee_dataset,dataset,validators)
from analysis import features,stats
from visualization import charts
import pandas as pd
from pathlib import Path
import os
WORK_DIR = Path(os.getcwd()).resolve()
PATH = WORK_DIR/"data"/"dirty_cafe_sales.csv"
def get_content(path = PATH ):   
    try:
        df = pd.read_csv(path,encoding="utf-8-sig")
        return df    
    except FileNotFoundError:
        print("请输入正确路径")
    except UnicodeDecodeError:
        df = pd.read_csv(path,encoding="latin-1")
        return df
def main():    
    while True:
        command = input("请输入命令：").strip()
        try:
            if command == "import":
                path = input("请输入文件路径，默认为dirty_cafe_sale.csv:").strip()
                if path == "":
                    print(get_content())
                else:
                    print(get_content(path))
                print("已导入，注意：重复的有效操作仅保留最后一次")
                continue
            if command == "clean":
                print("未接入功能，请稍后")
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



if __name__=="__main__":
    print("这是一个简单的数据清洗和统计分析工具包\n")
    print("你可以输入以下的命令来获取一些有用的结果\n")
    print("可用命令: import , clean , analysis ,chart")
    main()