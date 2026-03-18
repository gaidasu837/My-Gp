"""
import_to_mysql.py
将合并后的 Excel 文件导入 MySQL 的 house 表
"""

import pandas as pd
from sqlalchemy import create_engine
import pymysql
import json

# MySQL 连接配置
MYSQL_HOST = 'localhost'
MYSQL_PORT = 3306
MYSQL_USER = 'root'          # 请修改
MYSQL_PASSWORD = ''  # 请修改
MYSQL_DATABASE = 'house_rec'

# 输入文件
EXCEL_FILE = r'final_all_cities.xlsx'

def main():
    # 读取 Excel
    df = pd.read_excel(EXCEL_FILE)
    print(f"读取到 {len(df)} 条记录")

    # 处理可能的 NaN 值，将 NaN 替换为 None
    df = df.where(pd.notnull(df), None)

    # 确保 image_urls 字段是字符串（JSON 格式），因为数据库存 JSON，pandas 会处理
    # 如果 image_urls 已经是字符串，则无需转换

    # 创建数据库连接
    engine = create_engine(f'mysql+pymysql://{MYSQL_USER}:{MYSQL_PASSWORD}@{MYSQL_HOST}:{MYSQL_PORT}/{MYSQL_DATABASE}?charset=utf8mb4')

    # 写入 MySQL 表，如果表已存在则追加数据（不覆盖）
    df.to_sql(name='house', con=engine, if_exists='append', index=False, chunksize=100)

    print("数据导入完成！")

if __name__ == '__main__':
    main()