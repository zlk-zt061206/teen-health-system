# =============== 青少年健康分析系统 - Streamlit公网版 ===============
import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, time, timedelta
import base64
from io import BytesIO, StringIO
import tempfile
import traceback
import zipfile
import plotly.graph_objects as go
import plotly.express as px

st.set_page_config(
    page_title="青少年健康分析系统",
    page_icon="🏫",
    layout="wide"
)

# ==================== 辅助函数 ====================
def get_bmi_standard(age: int, gender: str) -> tuple:
    """根据年龄和性别返回BMI标准范围"""
    if age < 18:
        if 12 <= age <= 14:
            return (16.5, 23.5)
        elif 15 <= age <= 17:
            return (17.0, 24.0)
        else:
            return (18.5, 24.0)
    else:
        return (18.5, 24.0)

def calculate_msfsc(row: pd.Series) -> float:
    """计算MSFsc指标"""
    try:
        workday_bedtime = row.get("workday_bedtime_hour", np.nan)
        workday_sleep_duration = row.get("workday_sleep_duration", np.nan)
        if pd.isna(workday_bedtime) or pd.isna(workday_sleep_duration):
            return np.nan

        MSW = workday_bedtime + (workday_sleep_duration / 2)

        free_bedtime = row.get("free_bedtime_hour", np.nan)
        free_sleep_duration = row.get("free_sleep_duration", np.nan)
        if pd.isna(free_bedtime) or pd.isna(free_sleep_duration):
            return np.nan

        MSF = free_bedtime + (free_sleep_duration / 2)
        avg_weekly_sleep = (workday_sleep_duration * 5 + free_sleep_duration * 2) / 7
        sleep_debt_correction = (free_sleep_duration - avg_weekly_sleep) / 2
        MSFsc = MSF - sleep_debt_correction

        if MSFsc >= 24:
            MSFsc -= 24
        elif MSFsc < 0:
            MSFsc += 24

        return round(MSFsc, 2)
    except Exception as e:
        return np.nan

def classify_chronotype(msfsc: float, percentiles: dict = None) -> str:
    """划分时间型"""
    if pd.isna(msfsc):
        return "数据缺失"

    if percentiles is None:
        if msfsc < 4.5:
            return "早起型"
        elif msfsc <= 6.5:
            return "中间型"
        else:
            return "晚睡型"
    else:
        if msfsc < percentiles.get("p25", 4.5):
            return "早起型"
        elif msfsc <= percentiles.get("p75", 6.5):
            return "中间型"
        else:
            return "晚睡型"

def calculate_social_jetlag(row: pd.Series) -> float:
    """计算社会时差"""
    try:
        workday_bedtime = row.get("workday_bedtime_hour", np.nan)
        workday_sleep_duration = row.get("workday_sleep_duration", np.nan)
        free_bedtime = row.get("free_bedtime_hour", np.nan)
        free_sleep_duration = row.get("free_sleep_duration", np.nan)

        if any(pd.isna(x) for x in [workday_bedtime, workday_sleep_duration, free_bedtime, free_sleep_duration]):
            return np.nan

        MSW = workday_bedtime + (workday_sleep_duration / 2)
        MSF = free_bedtime + (free_sleep_duration / 2)
        social_jetlag = abs(MSF - MSW)

        if social_jetlag > 12:
            social_jetlag = 24 - social_jetlag

        return round(social_jetlag, 2)
    except:
        return np.nan

def time_to_hour(time_val) -> float:
    """将时间转换为小时数"""
    if pd.isna(time_val):
        return np.nan

    if isinstance(time_val, time):
        return round(time_val.hour + time_val.minute / 60 + time_val.second / 3600, 2)

    time_str = str(time_val).strip()
    if time_str == "" or time_str.lower() == "nan":
        return np.nan

    for fmt in ["%H:%M", "%H:%M:%S", "%H.%M", "%H.%M.%S"]:
        try:
            if fmt == "%H.%M" or fmt == "%H.%M.%S":
                time_str = time_str.replace(":", ".")
            dt = datetime.strptime(time_str, fmt)
            return round(dt.hour + dt.minute / 60 + dt.second / 3600, 2)
        except:
            continue

    try:
        return float(time_str)
    except:
        return np.nan

def process_teen_health_data(mctq_df: pd.DataFrame, physical_df: pd.DataFrame):
    """处理青少年健康数据"""
    # 时间字段转换
    for col in mctq_df.columns:
        if any(keyword in col.lower() for keyword in ["time", "zeit", "bed", "wake", "sleep", "就寝", "起床"]):
            hour_col = f"{col}_hour"
            mctq_df[hour_col] = mctq_df[col].apply(time_to_hour)

    # 计算睡眠时长
    if "workday_sleep_duration" not in mctq_df.columns:
        if "workday_bedtime_hour" in mctq_df.columns and "workday_waketime_hour" in mctq_df.columns:
            mctq_df["workday_sleep_duration"] = np.where(
                mctq_df["workday_waketime_hour"] >= mctq_df["workday_bedtime_hour"],
                mctq_df["workday_waketime_hour"] - mctq_df["workday_bedtime_hour"],
                mctq_df["workday_waketime_hour"] + 24 - mctq_df["workday_bedtime_hour"]
            )

    if "free_sleep_duration" not in mctq_df.columns:
        if "free_bedtime_hour" in mctq_df.columns and "free_waketime_hour" in mctq_df.columns:
            mctq_df["free_sleep_duration"] = np.where(
                mctq_df["free_waketime_hour"] >= mctq_df["free_bedtime_hour"],
                mctq_df["free_waketime_hour"] - mctq_df["free_bedtime_hour"],
                mctq_df["free_waketime_hour"] + 24 - mctq_df["free_bedtime_hour"]
            )

    # 计算MSFsc和社会时差
    mctq_df["MSFsc"] = mctq_df.apply(calculate_msfsc, axis=1)
    mctq_df["social_jetlag"] = mctq_df.apply(calculate_social_jetlag, axis=1)

    # 划分时间型
    if len(mctq_df) > 10:
        msfsc_values = mctq_df["MSFsc"].dropna()
        if len(msfsc_values) > 0:
            percentiles = {"p25": np.percentile(msfsc_values, 25), "p75": np.percentile(msfsc_values, 75)}
            mctq_df["chronotype"] = mctq_df["MSFsc"].apply(lambda x: classify_chronotype(x, percentiles))
        else:
            mctq_df["chronotype"] = "数据缺失"
    else:
        mctq_df["chronotype"] = mctq_df["MSFsc"].apply(classify_chronotype)

    # 字段名映射
    field_mapping = {
        "bmi": "BMI", "bodyFatRate": "体脂率(%)", "sleepHour": "睡眠时长(h)",
        "heartRate": "心率(次/分)", "class": "班级", "grade": "年级",
        "age": "年龄", "gender": "性别"
    }

    for old_name, new_name in field_mapping.items():
        if old_name in physical_df.columns:
            physical_df = physical_df.rename(columns={old_name: new_name})

    # BMI风险评估
    def assess_bmi_risk(row):
        if "BMI" not in row or pd.isna(row["BMI"]):
            return "数据缺失"

        bmi = row["BMI"]
        age = row.get("年龄", 15)
        gender = row.get("性别", "男")
        bmi_min, bmi_max = get_bmi_standard(age, gender)

        if bmi < bmi_min:
            return "偏瘦"
        elif bmi <= bmi_max:
            return "正常"
        elif bmi <= bmi_max + 3:
            return "超重"
        else:
            return "肥胖"

    if "BMI" in physical_df.columns:
        physical_df["BMI_风险等级"] = physical_df.apply(assess_bmi_risk, axis=1)

    # 体脂率评估
    def assess_bodyfat_risk(row):
        if "体脂率(%)" not in row or pd.isna(row["体脂率(%)"]):
            return "数据缺失"

        bodyfat = row["体脂率(%)"]
        gender = row.get("性别", "男")
        age = row.get("年龄", 15)

        if gender == "男":
            if age <= 14:
                if bodyfat < 10: return "偏低"
                elif bodyfat <= 20: return "正常"
                elif bodyfat <= 25: return "偏高"
                else: return "过高"
            else:
                if bodyfat < 8: return "偏低"
                elif bodyfat <= 20: return "正常"
                elif bodyfat <= 25: return "偏高"
                else: return "过高"
        else:
            if age <= 14:
                if bodyfat < 15: return "偏低"
                elif bodyfat <= 25: return "正常"
                elif bodyfat <= 30: return "偏高"
                else: return "过高"
            else:
                if bodyfat < 21: return "偏低"
                elif bodyfat <= 33: return "正常"
                elif bodyfat <= 39: return "偏高"
                else: return "过高"

    if "体脂率(%)" in physical_df.columns:
        physical_df["体脂率_风险等级"] = physical_df.apply(assess_bodyfat_risk, axis=1)

    # 睡眠时长评估
    def assess_sleep_risk(row):
        if "睡眠时长(h)" not in row or pd.isna(row["睡眠时长(h)"]):
            return "数据缺失"

        sleep_hours = row["睡眠时长(h)"]
        age = row.get("年龄", 15)

        if age < 14:
            if sleep_hours >= 9: return "充足"
            elif sleep_hours >= 8: return "不足"
            elif sleep_hours >= 7: return "严重不足"
            else: return "极度不足"
        else:
            if sleep_hours >= 8: return "充足"
            elif sleep_hours >= 7: return "不足"
            elif sleep_hours >= 6: return "严重不足"
            else: return "极度不足"

    if "睡眠时长(h)" in physical_df.columns:
        physical_df["睡眠_风险等级"] = physical_df.apply(assess_sleep_risk, axis=1)

    # 心率评估
    def assess_heartrate_risk(row):
        if "心率(次/分)" not in row or pd.isna(row["心率(次/分)"]):
            return "数据缺失"

        heartrate = row["心率(次/分)"]
        age = row.get("年龄", 15)

        if age < 14:
            if 70 <= heartrate <= 110: return "正常"
            elif heartrate < 70: return "过缓"
            else: return "过速"
        else:
            if 60 <= heartrate <= 100: return "正常"
            elif heartrate < 60: return "过缓"
            else: return "过速"

    if "心率(次/分)" in physical_df.columns:
        physical_df["心率_风险等级"] = physical_df.apply(assess_heartrate_risk, axis=1)

    # 确定合并键
    merge_key = "userId"
    if merge_key not in mctq_df.columns:
        for key in ["user_id", "id", "学号", "student_id", "姓名"]:
            if key in mctq_df.columns and key in physical_df.columns:
                merge_key = key
                break

    if merge_key in mctq_df.columns and merge_key in physical_df.columns:
        merged_df = pd.merge(mctq_df, physical_df, on=merge_key, how="outer")
    else:
        merged_df = pd.concat([mctq_df, physical_df], axis=1)

    # 综合风险评估
    def assess_comprehensive_risk(row):
        risk_scores = []
        risk_details = []

        # BMI风险评分
        bmi_risk = row.get("BMI_风险等级", "数据缺失")
        if bmi_risk == "肥胖":
            risk_scores.append(3)
            risk_details.append("肥胖")
        elif bmi_risk == "超重":
            risk_scores.append(2)
            risk_details.append("超重")
        elif bmi_risk == "偏瘦":
            risk_scores.append(1)
            risk_details.append("偏瘦")

        # 体脂率风险
        bodyfat_risk = row.get("体脂率_风险等级", "数据缺失")
        if bodyfat_risk == "过高":
            risk_scores.append(3)
            risk_details.append("体脂过高")
        elif bodyfat_risk == "偏高":
            risk_scores.append(2)
            risk_details.append("体脂偏高")
        elif bodyfat_risk == "偏低":
            risk_scores.append(1)
            risk_details.append("体脂偏低")

        # 睡眠风险
        sleep_risk = row.get("睡眠_风险等级", "数据缺失")
        if sleep_risk == "极度不足":
            risk_scores.append(3)
            risk_details.append("睡眠极度不足")
        elif sleep_risk == "严重不足":
            risk_scores.append(2)
            risk_details.append("睡眠严重不足")
        elif sleep_risk == "不足":
            risk_scores.append(1)
            risk_details.append("睡眠不足")

        # 心率风险
        heartrate_risk = row.get("心率_风险等级", "数据缺失")
        if heartrate_risk in ["过速", "过缓"]:
            risk_scores.append(2)
            risk_details.append(f"心率{heartrate_risk}")

        # 时间型风险
        chronotype = row.get("chronotype", "")
        social_jetlag = row.get("social_jetlag", np.nan)

        if chronotype == "晚睡型":
            risk_scores.append(2)
            risk_details.append("晚睡型")

        if not pd.isna(social_jetlag) and social_jetlag > 2:
            risk_scores.append(2)
            risk_details.append(f"社会时差大({social_jetlag}h)")

        # 计算总分
        total_score = sum(risk_scores) if risk_scores else 0

        # 确定风险等级
        if total_score >= 6:
            risk_level = "高风险"
        elif total_score >= 3:
            risk_level = "中风险"
        elif total_score >= 1:
            risk_level = "低风险"
        else:
            risk_level = "正常"

        return pd.Series([risk_level, total_score, "；".join(risk_details)])

    # 应用风险评估
    risk_result = merged_df.apply(assess_comprehensive_risk, axis=1, result_type="expand")
    merged_df[["综合风险等级", "风险总分", "风险详情"]] = risk_result

    # 个人报告字段
    personal_cols = [
        merge_key, "姓名", "年龄", "性别", "班级", "年级",
        "BMI", "BMI_风险等级", "体脂率(%)", "体脂率_风险等级",
        "睡眠时长(h)", "睡眠_风险等级", "心率(次/分)", "心率_风险等级",
        "MSFsc", "chronotype", "social_jetlag",
        "综合风险等级", "风险总分", "风险详情"
    ]
    personal_cols = [col for col in personal_cols if col in merged_df.columns]
    personal_report = merged_df[personal_cols].copy()

    # 群体统计
    if "综合风险等级" in merged_df.columns:
        group_stat = merged_df.groupby("综合风险等级").agg({
            merge_key: "count",
            "BMI": "mean",
            "体脂率(%)": "mean",
            "睡眠时长(h)": "mean",
            "心率(次/分)": "mean",
            "MSFsc": "mean",
            "social_jetlag": "mean"
        }).rename(columns={merge_key: "人数"})
        group_stat["占比(%)"] = round(group_stat["人数"] / len(merged_df) * 100, 1)
    else:
        group_stat = pd.DataFrame()

    # 风险人员清单
    if "综合风险等级" in merged_df.columns:
        risk_persons = merged_df[merged_df["综合风险等级"].isin(["高风险", "中风险"])].copy()
        risk_persons["风险等级排序"] = risk_persons["综合风险等级"].map({
            "高风险": 1, "中风险": 2, "低风险": 3, "正常": 4
        })
        risk_persons = risk_persons.sort_values(["风险等级排序", "风险总分"])
        risk_persons = risk_persons.drop(columns=["风险等级排序"])
    else:
        risk_persons = pd.DataFrame()

    return personal_report, group_stat, risk_persons

# ==================== Streamlit界面 ====================
def main():
    # 页面标题
    st.title("🏫 青少年健康分析系统 - 批量处理版")
    st.markdown("---")
    
    # 侧边栏
    with st.sidebar:
        st.header("🔗 部署信息")
        st.info("""
        **公网访问地址：**  
        部署后自动生成，如：
        `
        https://xxx.streamlit.app
        `
        
        **支持功能：**
        1. 📁 批量上传数据
        2. 📊 自动分析处理
        3. 📈 可视化结果
        4. 📥 一键下载报告
        """)
        
        st.header("📁 数据格式要求")
        st.markdown("""
        **MCTQ问卷文件：**
        - CSV或Excel格式
        - 包含时间字段（如bedtime, waketime）
        
        **生理数据文件：**
        - CSV或Excel格式
        - 包含BMI、体脂率、睡眠时长等字段
        """)
        
        # 快速测试按钮
        if st.button("🚀 快速测试"):
            create_sample_data()
    
    # 主界面 - 文件上传
    st.header("📁 数据上传")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("MCTQ问卷数据")
        mctq_file = st.file_uploader(
            "上传MCTQ文件",
            type=['csv', 'xlsx'],
            help="支持CSV或Excel格式",
            key="mctq_upload"
        )
        
        if mctq_file:
            st.success(f"✅ 已上传: {mctq_file.name}")
            if st.button("预览MCTQ数据", key="preview_mctq"):
                try:
                    if mctq_file.name.endswith('.csv'):
                        df = pd.read_csv(mctq_file)
                    else:
                        df = pd.read_excel(mctq_file)
                    st.dataframe(df.head(), use_container_width=True)
                    st.write(f"数据形状: {df.shape}")
                except Exception as e:
                    st.error(f"读取失败: {str(e)}")
    
    with col2:
        st.subheader("生理健康数据")
        physical_file = st.file_uploader(
            "上传生理数据文件",
            type=['csv', 'xlsx'],
            help="支持CSV或Excel格式",
            key="physical_upload"
        )
        
        if physical_file:
            st.success(f"✅ 已上传: {physical_file.name}")
            if st.button("预览生理数据", key="preview_physical"):
                try:
                    if physical_file.name.endswith('.csv'):
                        df = pd.read_csv(physical_file)
                    else:
                        df = pd.read_excel(physical_file)
                    st.dataframe(df.head(), use_container_width=True)
                    st.write(f"数据形状: {df.shape}")
                except Exception as e:
                    st.error(f"读取失败: {str(e)}")
    
    # 分析按钮
    if st.button("🚀 开始批量分析", type="primary", use_container_width=True):
        if not mctq_file or not physical_file:
            st.error("请上传两个文件！")
            return
        
        with st.spinner("正在处理数据，请稍候..."):
            try:
                # 读取文件
                if mctq_file.name.endswith('.csv'):
                    mctq_df = pd.read_csv(mctq_file)
                else:
                    mctq_df = pd.read_excel(mctq_file)
                
                if physical_file.name.endswith('.csv'):
                    physical_df = pd.read_csv(physical_file)
                else:
                    physical_df = pd.read_excel(physical_file)
                
                # 处理数据
                progress_bar = st.progress(0)
                
                # 模拟处理进度
                for i in range(100):
                    progress_bar.progress(i + 1)
                
                personal_report, group_stat, risk_persons = process_teen_health_data(mctq_df, physical_df)
                
                # 存储到session state
                st.session_state.personal_report = personal_report
                st.session_state.group_stat = group_stat
                st.session_state.risk_persons = risk_persons
                
                progress_bar.empty()
                st.success(f"✅ 分析完成！共处理 {len(personal_report)} 条学生数据")
                
            except Exception as e:
                st.error(f"处理失败: {str(e)}")
                st.code(traceback.format_exc())
    
    # 显示结果
    if 'personal_report' in st.session_state:
        show_results()
    
    # 页脚
    st.markdown("---")
    st.markdown("🏫 青少年健康分析系统 | © 2024 | 版本 2.0（公网部署版）")

def show_results():
    """显示分析结果"""
    personal_report = st.session_state.personal_report
    group_stat = st.session_state.group_stat
    risk_persons = st.session_state.risk_persons
    
    # 总体统计
    st.header("📊 分析结果概览")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        total = len(personal_report)
        st.metric("总人数", total)
    
    with col2:
        high_risk = len(risk_persons[risk_persons["综合风险等级"] == "高风险"]) if not risk_persons.empty else 0
        st.metric("高风险人数", high_risk, delta=f"{high_risk/total*100:.1f}%")
    
    with col3:
        medium_risk = len(risk_persons[risk_persons["综合风险等级"] == "中风险"]) if not risk_persons.empty else 0
        st.metric("中风险人数", medium_risk, delta=f"{medium_risk/total*100:.1f}%")
    
    with col4:
        avg_score = personal_report["风险总分"].mean() if "风险总分" in personal_report.columns else 0
        st.metric("平均风险分", f"{avg_score:.1f}")
    
    # 数据可视化
    st.header("📈 数据可视化")
    
    tab1, tab2, tab3 = st.tabs(["📊 风险分布", "📋 详细数据", "👥 风险人员"])
    
    with tab1:
        # 风险分布图
        if not group_stat.empty:
            fig = go.Figure(data=[
                go.Bar(
                    x=group_stat.index,
                    y=group_stat["人数"],
                    marker_color=['#e74c3c', '#f39c12', '#27ae60', '#3498db'],
                    text=group_stat["人数"],
                    textposition='auto',
                )
            ])
            fig.update_layout(
                title="综合风险等级分布",
                xaxis_title="风险等级",
                yaxis_title="人数",
                template="plotly_white",
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # 班级对比
        if "班级" in personal_report.columns:
            class_stats = personal_report.groupby("班级").agg({
                "风险总分": "mean",
                "姓名": "count"
            }).round(2).reset_index()
            class_stats = class_stats.rename(columns={"姓名": "人数"})
            
            fig = px.bar(
                class_stats, 
                x="班级", 
                y="风险总分",
                color="风险总分",
                text="风险总分",
                color_continuous_scale=["#27ae60", "#f39c12", "#e74c3c"],
                title="各班级平均风险总分"
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        st.subheader("详细数据（前20行）")
        st.dataframe(personal_report.head(20), use_container_width=True)
        
        # 筛选功能
        st.subheader("🔍 数据筛选")
        
        col1, col2 = st.columns(2)
        
        with col1:
            risk_filter = st.selectbox(
                "风险等级筛选",
                ['所有', '高风险', '中风险', '低风险', '正常']
            )
        
        with col2:
            if "班级" in personal_report.columns:
                classes = ['所有班级'] + sorted(personal_report['班级'].dropna().unique().tolist())
                class_filter = st.selectbox("班级筛选", classes)
            else:
                class_filter = '所有班级'
        
        # 应用筛选
        filtered_df = personal_report.copy()
        
        if risk_filter != '所有' and "综合风险等级" in filtered_df.columns:
            filtered_df = filtered_df[filtered_df["综合风险等级"] == risk_filter]
        
        if class_filter != '所有班级' and "班级" in filtered_df.columns:
            filtered_df = filtered_df[filtered_df["班级"] == class_filter]
        
        st.write(f"筛选结果：{len(filtered_df)} 条记录")
        st.dataframe(filtered_df, use_container_width=True)
    
    with tab3:
        st.subheader("⚠️ 风险人员清单")
        
        if not risk_persons.empty:
            st.dataframe(risk_persons, use_container_width=True)
            
            # 高风险人员统计
            high_risk_df = risk_persons[risk_persons["综合风险等级"] == "高风险"]
            if not high_risk_df.empty:
                st.subheader("🔥 高风险人员详情")
                st.dataframe(high_risk_df, use_container_width=True)
        else:
            st.success("🎉 无风险人员，所有学生健康状况良好！")
    
    # 下载功能
    st.header("💾 下载分析报告")
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        # 个人报告CSV
        csv = personal_report.to_csv(index=False, encoding='utf-8-sig')
        st.download_button(
            label="📥 个人报告 (CSV)",
            data=csv,
            file_name=f"个人健康报告_{timestamp}.csv",
            mime="text/csv"
        )
    
    with col2:
        # 风险人员清单
        if not risk_persons.empty:
            csv = risk_persons.to_csv(index=False, encoding='utf-8-sig')
            st.download_button(
                label="📥 风险人员 (CSV)",
                data=csv,
                file_name=f"风险人员清单_{timestamp}.csv",
                mime="text/csv"
            )
    
    with col3:
        # Excel完整报告
        @st.cache_data
        def create_excel_report():
            output = BytesIO()
            with pd.ExcelWriter(output, engine='openpyxl') as writer:
                personal_report.to_excel(writer, sheet_name='个人报告', index=False)
                group_stat.to_excel(writer, sheet_name='群体统计')
                if not risk_persons.empty:
                    risk_persons.to_excel(writer, sheet_name='风险人员', index=False)
            return output.getvalue()
        
        excel_data = create_excel_report()
        st.download_button(
            label="📥 完整报告 (Excel)",
            data=excel_data,
            file_name=f"健康分析报告_{timestamp}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )
    
    with col4:
        # ZIP打包下载
        @st.cache_data
        def create_zip_file():
            zip_buffer = BytesIO()
            with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zip_file:
                # 个人报告
                csv_buffer = StringIO()
                personal_report.to_csv(csv_buffer, index=False, encoding='utf-8-sig')
                zip_file.writestr(f"个人健康报告_{timestamp}.csv", csv_buffer.getvalue())
                
                # 群体统计
                csv_buffer = StringIO()
                group_stat.to_csv(csv_buffer, encoding='utf-8-sig')
                zip_file.writestr(f"群体健康统计_{timestamp}.csv", csv_buffer.getvalue())
                
                # 风险人员
                if not risk_persons.empty:
                    csv_buffer = StringIO()
                    risk_persons.to_csv(csv_buffer, index=False, encoding='utf-8-sig')
                    zip_file.writestr(f"风险人员清单_{timestamp}.csv", csv_buffer.getvalue())
                
                # Excel报告
                excel_buffer = BytesIO()
                with pd.ExcelWriter(excel_buffer, engine='openpyxl') as writer:
                    personal_report.to_excel(writer, sheet_name='个人报告', index=False)
                    group_stat.to_excel(writer, sheet_name='群体统计')
                    if not risk_persons.empty:
                        risk_persons.to_excel(writer, sheet_name='风险人员', index=False)
                zip_file.writestr(f"健康分析报告_{timestamp}.xlsx", excel_buffer.getvalue())
            
            zip_buffer.seek(0)
            return zip_buffer.getvalue()
        
        zip_data = create_zip_file()
        st.download_button(
            label="📦 完整包 (ZIP)",
            data=zip_data,
            file_name=f"健康分析报告包_{timestamp}.zip",
            mime="application/zip"
        )

def create_sample_data():
    """创建示例数据用于测试"""
    import io
    
    # 创建示例MCTQ数据
    mctq_data = {
        'userId': ['S001', 'S002', 'S003', 'S004', 'S005'],
        '姓名': ['张三', '李四', '王五', '赵六', '钱七'],
        'workday_bedtime': ['22:30', '23:00', '22:00', '23:30', '22:15'],
        'workday_waketime': ['06:30', '07:00', '06:00', '07:30', '06:45'],
        'free_bedtime': ['23:30', '00:30', '23:00', '01:00', '23:15'],
        'free_waketime': ['08:30', '09:00', '08:00', '10:00', '08:45']
    }
    mctq_df = pd.DataFrame(mctq_data)
    
    # 创建示例生理数据
    physical_data = {
        'userId': ['S001', 'S002', 'S003', 'S004', 'S005'],
        'age': [15, 16, 14, 17, 15],
        'gender': ['男', '女', '男', '女', '男'],
        'class': ['高一(1)班', '高一(2)班', '高一(1)班', '高一(3)班', '高一(2)班'],
        'BMI': [18.5, 22.3, 24.5, 19.2, 27.8],
        '体脂率': [15.2, 25.3, 18.7, 28.5, 32.1],
        '睡眠时长': [7.5, 8.2, 6.8, 7.9, 5.5],
        '心率': [78, 85, 92, 76, 105]
    }
    physical_df = pd.DataFrame(physical_data)
    
    # 提供下载
    mctq_csv = mctq_df.to_csv(index=False, encoding='utf-8-sig')
    physical_csv = physical_df.to_csv(index=False, encoding='utf-8-sig')
    
    st.sidebar.success("✅ 示例数据已生成")
    
    col1, col2 = st.sidebar.columns(2)
    
    with col1:
        st.sidebar.download_button(
            label="下载MCTQ示例",
            data=mctq_csv,
            file_name="mctq_sample.csv",
            mime="text/csv"
        )
    
    with col2:
        st.sidebar.download_button(
            label="下载生理数据示例",
            data=physical_csv,
            file_name="physical_sample.csv",
            mime="text/csv"
        )

if __name__ == "__main__":
    main()
