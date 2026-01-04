import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import warnings
warnings.filterwarnings('ignore')

#全局设置深色
st.set_page_config(
    page_title="学生成绩分析与预测系统",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 自定义CSS
st.markdown("""
<style>
/* 全局深色背景+文字颜色 */
[data-testid="stAppViewContainer"] {
    background-color: #000000;
    color: #ffffff;
}
[data-testid="stSidebar"] {
    background-color: #121212;
    color: #ffffff;
    padding-top: 20px;
}
[data-testid="stHeader"] {
    background-color: #000000;
}
[data-testid="stToolbar"] {
    color: #ffffff;
}

/* 标题样式（匹配参考图字体） */
h1 {
    color: #ffffff;
    font-weight: 600;
    font-size: 22px;
    margin-bottom: 15px;
}
h2 {
    color: #ffffff;
    font-weight: 500;
    font-size: 18px;
    margin-bottom: 10px;
}
h3 {
    color: #ffffff;
    font-weight: 500;
    font-size: 16px;
    margin-bottom: 8px;
}
p, div, span, label {
    color: #cccccc;
    font-size: 14px;
}

/* 输入框/下拉框样式 */
.stTextInput > div > div > input,
.stSelectbox > div > div > select,
.stNumberInput > div > div > input {
    background-color: #2d2d2d;
    color: #ffffff;
    border: 1px solid #444444;
    border-radius: 2px;
    height: 30px;
    font-size: 14px;
}

/* 按钮样式 */
.stFormSubmitButton > button {
    background-color: #d13438;
    color: #ffffff;
    border: none;
    border-radius: 2px;
    padding: 6px 15px;
    font-size: 14px;
    margin-top: 10px;
}
.stFormSubmitButton > button:hover {
    background-color: #a82a2e;
}

/* 分割线 */
hr {
    border: 1px solid #2d2d2d;
    margin: 15px 0;
}

/* 表格样式（参考图深色表格） */
.stDataFrame {
    background-color: #121212;
    color: #cccccc;
    font-size: 12px;
    border: none;
}
.stDataFrame th {
    background-color: #2d2d2d;
    color: #ffffff;
    border: none;
}
.stDataFrame td {
    border: none;
}

/* 侧边栏导航 */
[data-testid="stSidebarNav"] {
    padding-top: 0;
}
[data-testid="stSidebarNav"] > ul {
    padding-left: 0;
}
[data-testid="stSidebarNav"] li {
    padding: 5px 10px;
}
[data-testid="stSidebarNav"] li:hover {
    background-color: #2d2d2d;
}

/* 图表容器背景透明+无外框 */
.plotly-graph-div {
    background-color: transparent !important;
    border: none !important;
}

/* ========== 参数条样式（关键新增） ========== */
.param-bar {
    display: flex;
    align-items: center;
    margin: 5px 0;
}
.param-label {
    width: 120px;
    color: #cccccc;
    font-size: 14px;
}
.param-line {
    flex: 1;
    height: 2px;
    background-color: #444444;
    position: relative;
}
.param-dot {
    position: absolute;
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background-color: #d13438;
    top: -3px;
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_and_prepare_data():
    # 专业列表
    majors = ['人工智能', '金融科技', '大数据管理', '财务管理', '电子商务', '信息工程']
    genders = ['男', '女']
    
    np.random.seed(42)
    data = {
        '性别': np.random.choice(genders, 50000),
        '专业': np.random.choice(majors, 50000),
        '每周学习时长（小时）': np.random.uniform(5, 40, 50000),
        '上课出勤率': np.random.uniform(0.6, 1.0, 50000),
        '期中考试分数': np.random.uniform(40, 100, 50000),
        '期末考试分数': np.random.uniform(40, 100, 50000),
        '作业完成率': np.random.uniform(0.7, 1.0, 50000)
    }
    df = pd.DataFrame(data)
    
    # 各专业统计数据
    major_stats = pd.DataFrame({
        '平均每周学习时长(小时)': [20.1, 19.8, 23.6, 18.9, 19.5, 21.2],
        '期中考试平均分': [82.3, 76.5, 86.8, 74.7, 75.8, 80.5],
        '期末考试平均分': [84.5, 79.2, 88.6, 77.3, 78.1, 82.8],
        '平均上课出勤率': [0.90, 0.87, 0.98, 0.83, 0.85, 0.88]
    }, index=majors)
    
    # 各专业性别比例
    gender_ratio = pd.DataFrame({
        '女性比例(%)': [41.8, 52.1, 79.8, 48.9, 45.2, 43.5],
        '男性比例(%)': [58.2, 47.9, 20.2, 51.1, 54.8, 56.5]
    }, index=majors)
    
    df_model = df.copy()
    df_model['性别_编码'] = df_model['性别'].map({'男': 0, '女': 1})
    major_dummies = pd.get_dummies(df_model['专业'], prefix='专业')
    df_model = pd.concat([df_model, major_dummies], axis=1)
    
    return df, df_model, major_stats, gender_ratio, majors


@st.cache_resource
def train_linear_regression(df_model):
    features = [
        '性别_编码', '每周学习时长（小时）', '上课出勤率', '期中考试分数', '作业完成率',
        '专业_人工智能', '专业_金融科技', '专业_大数据管理', '专业_财务管理', '专业_电子商务', '专业_信息工程'
    ]
    for feature in features:
        if feature not in df_model.columns:
            df_model[feature] = 0
    X = df_model[features].values
    y = df_model['期末考试分数'].values
    X = np.hstack([np.ones((X.shape[0], 1)), X])
    try:
        X_T = X.T
        X_T_X = np.dot(X_T, X)
        X_T_X += np.eye(X_T_X.shape[0]) * 1e-6
        X_T_X_inv = np.linalg.inv(X_T_X)
        coefficients = np.dot(np.dot(X_T_X_inv, X_T), y)
    except:
        coefficients = np.array([10.0] + [0.5]*len(features))
    return coefficients, features

#成绩预测函数
def predict_student_score(coefficients, student_data, features, majors):
    feature_values = []
    feature_values.append(1 if student_data['性别'] == '女' else 0)
    feature_values.append(student_data['每周学习时长'])
    feature_values.append(student_data['上课出勤率'])
    feature_values.append(student_data['期中考试分数'])
    feature_values.append(student_data['作业完成率'])
    for major in majors:
        feature_values.append(1 if student_data['专业'] == major else 0)
    X_pred = np.array([1.0] + feature_values)
    predicted_score = np.dot(X_pred, coefficients)
    return round(max(0, min(100, predicted_score)), 1)

#页面组件
def show_project_intro():
    st.title("🎯 学生成绩分析与预测系统")
    st.markdown("---")
    st.subheader("📋 项目概述")
    st.markdown("""
    本项目是一个基于Streamlit的学生成绩分析平台，通过数据可视化和机器学习技术，
    帮助教育工作者和学生深入了解学业表现，并预测期末考试成绩。
    """)
    st.subheader("主要特点：")
    st.markdown("""
    - 📊 数据可视化：多维度展示学生学业数据
    - 📈 专业分析：多维度的专业统计分析
    - 🤖 智能预测：基于学习模型的成绩预测
    - 💡 学习建议：根据预测结果提供个性化反馈
    """)
    st.subheader("🎯 项目目标")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("#### 🎯 目标一：分析影响因素")
        st.markdown("""
        - 识别关键学习指标
        - 探索成绩相关因素
        - 提供数据支持决策
        """)
    with col2:
        st.markdown("#### 📊 目标二：可视化展示")
        st.markdown("""
        - 专业对比分析
        - 性别差异研究
        - 学习模式识别
        """)
    with col3:
        st.markdown("#### 🤖 目标三：成绩预测")
        st.markdown("""
        - 机器学习模型
        - 个性化预测
        - 及时干预预警
        """)
    st.subheader("🔧 技术架构")
    arch1, arch2, arch3, arch4 = st.columns(4)
    with arch1:
        st.markdown("**前端框架**")
        st.markdown("Streamlit")
    with arch2:
        st.markdown("**数据处理**")
        st.markdown("Pandas\nNumPy")
    with arch3:
        st.markdown("**可视化**")
        st.markdown("Plotly\nMatplotlib")
    with arch4:
        st.markdown("**机器学习**")
        st.markdown("Scikit-Learn")


def show_data_analysis(df, major_stats, gender_ratio):
    st.title("📈 专业数据分析")
    st.markdown("---")
    
    # 1. 各专业男女性别比例
    st.subheader("1. 各专业男女性别比例")
    col1, col2 = st.columns([3, 2])
    with col1:
        fig = go.Figure(data=[
            go.Bar(
                name='女性', 
                x=gender_ratio.index, 
                y=gender_ratio['女性比例(%)'], 
                marker_color='#8ab4f8',  # 浅蓝色
                width=0.3
            ),
            go.Bar(
                name='男性', 
                x=gender_ratio.index, 
                y=gender_ratio['男性比例(%)'], 
                marker_color='#1a73e8',  # 深蓝色
                width=0.3
            )
        ])
        fig.update_layout(
            barmode='group',
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#cccccc'),
            xaxis=dict(showgrid=False, tickangle=45),
            yaxis=dict(showgrid=False, range=[0, 100]),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=0, r=0, t=20, b=0)
        )
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        st.markdown("**性别比例数据**")
        # 表格样式（深色背景）
        st.dataframe(
            gender_ratio.round(1).reset_index().rename(columns={'index': '专业'}),
            use_container_width=True,
            height=200,
            hide_index=True
        )
    
    st.markdown("---")
    
    # 2. 各专业学习指标对比（柱状图+折线图叠加）
    st.subheader("2. 各专业学习指标对比")
    col1, col2 = st.columns([3, 2])
    with col1:
        fig = go.Figure()
        # 背景柱状图（浅蓝背景）
        fig.add_trace(go.Bar(
            x=major_stats.index,
            y=major_stats['期末考试平均分'],
            marker_color='#8ab4f8',
            opacity=0.5,
            name='期末成绩'
        ))
        # 折线图（橙色+绿色折线）
        fig.add_trace(go.Scatter(
            x=major_stats.index,
            y=major_stats['期中考试平均分'],
            mode='lines',
            line=dict(color='#fbbc05', width=2),
            name='期中考试'
        ))
        fig.add_trace(go.Scatter(
            x=major_stats.index,
            y=major_stats['期末考试平均分'],
            mode='lines',
            line=dict(color='#34a853', width=2),
            name='期末考试'
        ))
        fig.update_layout(
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#cccccc'),
            xaxis=dict(showgrid=False, tickangle=45),
            yaxis=dict(showgrid=False, range=[40, 100]),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=0, r=0, t=20, b=0)
        )
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        st.markdown("**详细数据**")
        st.dataframe(
            major_stats[['期中考试平均分', '期末考试平均分']].round(1).reset_index().rename(columns={'index': '专业'}),
            use_container_width=True,
            height=200,
            hide_index=True
        )
    
    st.markdown("---")
    
    # 3. 各专业出勤率分析（渐变色柱状图+右侧排名）
    st.subheader("3. 各专业出勤率分析")
    col1, col2 = st.columns([3, 2])
    with col1:
        fig = go.Figure(data=[
            go.Bar(
                x=major_stats.index,
                y=major_stats['平均上课出勤率'] * 100,
                marker_color=px.colors.sequential.YlGnBu,  # 渐变色（黄→绿→蓝）
                width=0.5
            )
        ])
        fig.update_layout(
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#cccccc'),
            xaxis=dict(showgrid=False, tickangle=45),
            yaxis=dict(showgrid=False, range=[0, 100]),
            margin=dict(l=0, r=0, t=20, b=0)
        )
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        st.markdown("**出勤率排名**")
        # 按出勤率降序排列
        attendance_rank = (major_stats['平均上课出勤率'] * 100).sort_values(ascending=False).round(1)
        st.dataframe(
            attendance_rank.reset_index().rename(columns={'index': '专业', 0: '出勤率(%)'}),
            use_container_width=True,
            height=200,
            hide_index=True
        )
    
    st.markdown("---")
    
    # 4. 大数据管理专业专项分析（指标卡片+双图表）
    st.subheader("4. 大数据管理专业专项分析")
    # 指标卡片（4个关键指标）
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown("**平均出勤率**")
        st.markdown("79.8%")
    with col2:
        st.markdown("**期中考试平均分**")
        st.markdown("86.8分")
    with col3:
        st.markdown("**期末考试平均分**")
        st.markdown("98.8%")
    with col4:
        st.markdown("**平均每周学习时长**")
        st.markdown("23.6小时")
    
    # 双图表（左侧散点图+右侧树状图）
    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown("#### 出勤率与期末成绩关系")
        bigdata_df = df[df['专业'] == '大数据管理'].sample(1000)
        fig = px.scatter(
            bigdata_df, 
            x='上课出勤率', 
            y='期末考试分数', 
            color_discrete_sequence=['#34a853'],
            opacity=0.7
        )
        fig.update_layout(
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#cccccc'),
            xaxis=dict(showgrid=False),
            yaxis=dict(showgrid=False),
            margin=dict(l=0, r=0, t=20, b=0)
        )
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        st.markdown("#### 专业学习时长分布")
        fig = go.Figure(go.Treemap(
            labels=['大数据管理', '学习时长'],
            parents=['', '大数据管理'],
            values=[23.6, 23.6],
            marker=dict(colors=['#34a853', '#34a853']),
            textinfo="label+value"
        ))
        fig.update_layout(
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#ffffff'),
            margin=dict(l=0, r=0, t=20, b=0)
        )
        st.plotly_chart(fig, use_container_width=True)

# 成绩预测函数
def show_score_prediction(coefficients, features, majors):
    st.title("期末成绩预测")
    st.markdown("---")
    st.markdown(
        '<div style="background-color: #2d2d2d; padding: 8px; border-radius: 2px; margin-bottom: 20px;">'
        '请输入学生的学习信息，系统将预测其期末成绩并提供学习建议'
        '</div>', unsafe_allow_html=True
    )
    
    # 左右分栏：左侧输入，右侧参数条
    col_input, col_param = st.columns([2, 1])
    with col_input:
        with st.form(key='prediction_form'):
            student_id = st.text_input("学号", value="12321321")
            gender = st.selectbox("性别", ["男", "女"], index=0)
            major = st.selectbox("专业", majors, index=5)
            weekly_hours = st.number_input("每周学习时长（小时）", min_value=5.0, max_value=40.0, value=10.0)
            attendance = st.number_input("上课出勤率", min_value=0.6, max_value=1.0, value=0.8)
            midterm_score = st.number_input("期中考试分数", min_value=0.0, max_value=100.0, value=60.0)
            homework_rate = st.number_input("作业完成率", min_value=0.7, max_value=1.0, value=0.8)
            submit_button = st.form_submit_button("预测期末成绩")
    
    # 右侧参数条（实时显示当前值位置）
    with col_param:
        hour_ratio = (weekly_hours - 5) / (40 - 5) * 100
        st.markdown(f"""
        <div class="param-bar">
            <div class="param-label">每周学习时长(小时)</div>
            <div class="param-line">
                <div class="param-dot" style="left: {hour_ratio}%;"></div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        attendance_ratio = attendance * 100
        st.markdown(f"""
        <div class="param-bar">
            <div class="param-label">上课出勤率</div>
            <div class="param-line">
                <div class="param-dot" style="left: {attendance_ratio}%;"></div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        midterm_ratio = midterm_score
        st.markdown(f"""
        <div class="param-bar">
            <div class="param-label">期中考试分数</div>
            <div class="param-line">
                <div class="param-dot" style="left: {midterm_ratio}%;"></div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        homework_ratio = homework_rate * 100
        st.markdown(f"""
        <div class="param-bar">
            <div class="param-label">作业完成率</div>
            <div class="param-line">
                <div class="param-dot" style="left: {homework_ratio}%;"></div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    # 预测结果处理
    if submit_button:
        student_data = {
            '学号': student_id, '性别': gender, '专业': major,
            '每周学习时长': weekly_hours, '上课出勤率': attendance,
            '期中考试分数': midterm_score, '作业完成率': homework_rate
        }
        predicted_score = predict_student_score(coefficients, student_data, features, majors)
        
        st.markdown("---")
        st.subheader("预测结果")
        st.markdown(f"""
        <div style="background-color: #34a853; color: white; padding: 4px 8px; border-radius: 2px; font-size: 14px; width: fit-content;">
            预测期末成绩: <strong>{predicted_score}</strong> 分
        </div>
        """, unsafe_allow_html=True)
        
        # 及格/不及格图片切换
        col_result_img = st.columns([1])[0]
        with col_result_img:
            if predicted_score >= 60:
                st.image("images/aa.png", use_container_width=True)
                st.markdown("<p style='color: #ffffff; text-align: center;'>恭喜！预测结果显示你会及格！</p>", unsafe_allow_html=True)
            else:
                st.image("images/bb.png", use_container_width=True)
                st.markdown("<p style='color: #ffffff; text-align: center;'>很遗憾，预测结果显示你未及格，请加强学习！</p>", unsafe_allow_html=True)


#主程序
def main():
    df, df_model, major_stats, gender_ratio, majors = load_and_prepare_data()
    coefficients, features = train_linear_regression(df_model)
    
    st.sidebar.title("📋 导航菜单")
    menu = ["项目介绍", "专业数据分析", "成绩预测"]
    choice = st.sidebar.radio("", menu, index=0)
    
    if choice == "项目介绍":
        show_project_intro()
    elif choice == "专业数据分析":
        show_data_analysis(df, major_stats, gender_ratio)
    elif choice == "成绩预测":
        show_score_prediction(coefficients, features, majors)


if __name__ == "__main__":
    main()
