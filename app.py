import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.express as px
import plotly.graph_objects as go

# Page config - WIDE LAYOUT
st.set_page_config(
    page_title="AI Assistant Clustering",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS - IMPROVED
st.markdown("""
<style>
    /* Main container lebih lebar */
    .main {
        max-width: 100%;
    }
    
    .block-container {
        padding-left: 1rem;
        padding-right: 1rem;
        padding-top: 1rem;
        padding-bottom: 1rem;
        max-width: 100%;
    }
    
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    
    .insight-box {
        background: #f0f9ff;
        border-left: 4px solid #3b82f6;
        padding: 15px;
        border-radius: 5px;
        margin: 10px 0;
    }
    
    .winner-badge {
        background: #10b981;
        color: white;
        padding: 10px 20px;
        border-radius: 20px;
        font-weight: bold;
        display: inline-block;
    }
    
    /* Plotly charts lebih jelas */
    .plotly-graph-div {
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
</style>
""", unsafe_allow_html=True)

# Load data & models
@st.cache_resource
def load_all():
    try:
        with open('kmeans_model.pkl', 'rb') as f:
            kmeans = pickle.load(f)
        with open('scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        with open('feature_names.pkl', 'rb') as f:
            features = pickle.load(f)
        with open('label_encoders.pkl', 'rb') as f:
            encoders = pickle.load(f)
        df = pd.read_csv('ai_assistant_clustered.csv')
        kmeans_profile = pd.read_csv('kmeans_cluster_profile.csv', index_col=0)
        comparison = pd.read_csv('algorithm_comparison.csv')
        return kmeans, scaler, features, encoders, df, kmeans_profile, comparison
    except Exception as e:
        st.error(f"❌ Error loading files: {e}")
        st.info("Make sure all files are in the same folder:")
        st.write("""
        - kmeans_model.pkl
        - scaler.pkl
        - feature_names.pkl
        - label_encoders.pkl
        - ai_assistant_clustered.csv
        - kmeans_cluster_profile.csv
        - algorithm_comparison.csv
        """)
        st.stop()

kmeans, scaler, features, encoders, df, profile, comparison = load_all()

# Get cluster name mapping
cluster_names = df.groupby('cluster_kmeans')['cluster_kmeans_name'].first().to_dict()

# Title
st.title("🤖 AI Assistant Usage Clustering Analysis")
st.markdown("**Perbandingan K-Means vs Hierarchical Clustering untuk Segmentasi User**")

# Sidebar
st.sidebar.title("📊 Navigation")
page = st.sidebar.radio("Choose Page:", [
    "🏠 Dashboard",
    "📈 K-Means Analysis", 
    "⚔️ Algorithm Comparison",
    "🔍 Session Explorer",
    "🎯 Custom Prediction"
])

st.sidebar.markdown("---")
st.sidebar.info(f"""
**Project Info:**
- Dataset: {len(df):,} sessions
- Algorithms: K-Means & Hierarchical
- Clusters: {df['cluster_kmeans'].nunique()}
- Silhouette: {comparison.loc[0, 'Silhouette Score']:.4f}
- DBI: {comparison.loc[0, 'Davies-Bouldin Index']:.4f}
""")

# ===== PAGE 1: DASHBOARD =====
if page == "🏠 Dashboard":
    st.header("📊 Project Overview")
    
    # Metrics
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Sessions", f"{len(df):,}")
    col2.metric("Clusters", df['cluster_kmeans'].nunique())
    col3.metric("Avg Satisfaction", f"{df['SatisfactionRating'].mean():.2f}/5")
    
    sil_score = comparison.loc[0, 'Silhouette Score']
    sil_quality = "✅ Excellent" if sil_score > 0.5 else "✅ Good" if sil_score > 0.3 else "⚠️ Fair"
    col4.metric("Silhouette Score", f"{sil_score:.4f}", sil_quality)
    
    st.markdown("---")
    
    # Key Insights
    st.subheader("🔍 Key Insights")
    
    cluster_dist = df['cluster_kmeans_name'].value_counts()
    largest_cluster = cluster_dist.index[0]
    largest_pct = (cluster_dist.values[0] / len(df) * 100)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        with st.expander("📈 Cluster Distribution & Metrics", expanded=True):
            st.markdown(f"""
            **Dominant Cluster:** {largest_cluster} ({largest_pct:.1f}%)
            
            **Clustering Quality:** Silhouette {sil_score:.4f} indicates **good separation**
            
            **Davies-Bouldin Index:** {comparison.loc[0, 'Davies-Bouldin Index']:.4f} {'✅ < 1.0 (Excellent!)' if comparison.loc[0, 'Davies-Bouldin Index'] < 1.0 else ''}
            """)
        
        with st.expander("💡 Actionable Insights", expanded=True):
            for cid in sorted(cluster_names.keys()):
                name = cluster_names[cid]
                count = profile.loc[cid, 'count']
                pct = profile.loc[cid, 'pct']
                st.markdown(f"**{name}:** {count:.0f} users ({pct:.1f}%)")
    
    with col2:
        fig = px.pie(df, names='cluster_kmeans_name', 
                     title='Cluster Distribution',
                     color_discrete_sequence=['#3b82f6', '#ec4899', '#f59e0b'])
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)

# ===== PAGE 2: K-MEANS ANALYSIS =====
elif page == "📈 K-Means Analysis":
    st.header("📈 K-Means Clustering Analysis")
    
    # Add cluster name column to profile
    profile_display = profile.copy()
    profile_display['Cluster Name'] = profile_display.index.map(cluster_names)
    cols_order = ['Cluster Name'] + [col for col in profile_display.columns if col != 'Cluster Name']
    profile_display = profile_display[cols_order]
    
    st.subheader("🎯 Cluster Profiles")
    st.dataframe(profile_display.style.background_gradient(cmap='coolwarm'), use_container_width=True)
    
    # Cluster interpretations
    st.subheader("📋 Cluster Interpretations")
    
    cols = st.columns(min(3, len(cluster_names)))
    for i, (cluster_id, name) in enumerate(cluster_names.items()):
        with cols[i % 3]:
            prof = profile.loc[cluster_id]
            st.markdown(f"""
            **{name}**
            - Count: {prof['count']:.0f} ({prof['pct']:.1f}%)
            - Avg Session: {prof['SessionLengthMin']:.1f} min
            - Avg Prompts: {prof['TotalPrompts']:.1f}
            - Satisfaction: {prof['SatisfactionRating']:.2f}/5
            """)
            
            if 'Power' in name:
                st.info("💡 Need advanced features & complex tools")
            elif 'Explorer' in name:
                st.info("💡 Benefit from in-app guides & tips")
            elif 'Quick' in name:
                st.info("💡 Need quick templates & shortcuts")
            else:
                st.info("💡 Custom support needed")
    
    st.subheader("📊 Interactive Scatter Plot")
    
    # WARNA CUSTOM - LEBIH KONTRAS & JELAS
    color_map = {
        '⚡ Quick Helpers': '#3b82f6',     # Biru cerah
        '🔍 Explorers': '#ec4899',         # Pink/magenta
        '💪 Power Users': '#f59e0b'        # Amber/orange
    }
    
    fig = px.scatter(
        df, 
        x='SessionLengthMin', 
        y='TotalPrompts',
        color='cluster_kmeans_name',
        hover_data=['SatisfactionRating', 'StudentLevel', 'TaskType'],
        title='Session Length vs Total Prompts by Cluster',
        color_discrete_map=color_map
    )
    
    fig.update_traces(
        marker=dict(
            size=8,
            opacity=0.75,
            line=dict(color='white', width=1)
        )
    )
    
    fig.update_layout(
        height=700,
        hovermode='closest',
        xaxis_title="Session Length (minutes)",
        yaxis_title="Total Prompts",
        font=dict(size=12),
        showlegend=True,
        legend=dict(
            x=1.02,
            y=1,
            bgcolor='rgba(0,0,0,0.5)',
            bordercolor='white',
            borderwidth=2
        )
    )
    
    st.plotly_chart(fig, use_container_width=True)

# ===== PAGE 3: ALGORITHM COMPARISON =====
elif page == "⚔️ Algorithm Comparison":
    st.header("⚔️ K-Means vs Hierarchical Clustering")
    
    # Winner declaration
    kmeans_sil = comparison.loc[0, 'Silhouette Score']
    hier_sil = comparison.loc[1, 'Silhouette Score']
    kmeans_db = comparison.loc[0, 'Davies-Bouldin Index']
    hier_db = comparison.loc[1, 'Davies-Bouldin Index']
    
    if kmeans_sil > hier_sil and kmeans_db < hier_db:
        winner = "K-Means"
        reason = "Higher Silhouette AND Lower Davies-Bouldin"
    elif hier_sil > kmeans_sil and hier_db < kmeans_db:
        winner = "Hierarchical"
        reason = "Higher Silhouette AND Lower Davies-Bouldin"
    else:
        winner = "Hierarchical" if hier_db < kmeans_db else "K-Means"
        reason = f"Lower Davies-Bouldin Index"
    
    st.markdown(f"""
    <div style='text-align: center; padding: 20px;'>
        <span class='winner-badge'>🏆 WINNER: {winner}</span>
        <p style='margin-top: 10px;'><i>{reason}</i></p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Metrics explanation - FIXED (TIDAK ADA KOTAK PUTIH)
    with st.expander("📖 Metrics Explanation (Click to expand)", expanded=False):
        st.markdown("""
        **Silhouette Score:** Range -1 to 1. Higher = better cluster separation. >0.3 = Good, >0.5 = Excellent
        
        **Davies-Bouldin Index:** Range 0 to ∞. Lower = better. **< 1.0 = Excellent separation** ✅
        
        **Calinski-Harabasz:** Higher = denser, well-separated clusters
        """)
    
    # Table
    st.subheader("📊 Comparison Table")
    st.dataframe(comparison, use_container_width=True)
    
    st.markdown("---")
    
    # Bar charts - BIGGER & BETTER LAYOUT
    col1, col2 = st.columns(2)
    
    with col1:
        fig = go.Figure(data=[
            go.Bar(x=comparison['Algorithm'], 
                   y=comparison['Silhouette Score'],
                   text=comparison['Silhouette Score'].apply(lambda x: f'{x:.4f}'),
                   textposition='auto',
                   marker=dict(
                       color=['#2563eb', '#10b981'],
                       line=dict(color='#000', width=2)
                   ))
        ])
        fig.update_layout(
            title='Silhouette Score (Higher=Better)',
            height=500,
            xaxis_title="Algorithm",
            yaxis_title="Score",
            showlegend=False,
            font=dict(size=12)
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        fig = go.Figure(data=[
            go.Bar(x=comparison['Algorithm'], 
                   y=comparison['Davies-Bouldin Index'],
                   text=comparison['Davies-Bouldin Index'].apply(lambda x: f'{x:.4f}'),
                   textposition='auto',
                   marker=dict(
                       color=['#ef4444', '#f59e0b'],
                       line=dict(color='#000', width=2)
                   ))
        ])
        fig.add_hline(y=1.0, line_dash="dash", line_color="#22c55e", 
                      annotation_text="Target < 1.0", annotation_position="right")
        fig.update_layout(
            title='Davies-Bouldin Index (Lower=Better)',
            height=500,
            xaxis_title="Algorithm",
            yaxis_title="Index",
            showlegend=False,
            font=dict(size=12)
        )
        st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("---")
    
    # Detailed comparison text
    st.subheader("📋 Detailed Metrics Breakdown")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.info(f"""
        **K-Means Results:**
        - Silhouette: {kmeans_sil:.4f} {'✅ Good' if kmeans_sil > 0.3 else '⚠️ Fair'}
        - Davies-Bouldin: {kmeans_db:.4f} {'✅ Excellent' if kmeans_db < 1.0 else '⚠️ Good'}
        - Calinski-Harabasz: {comparison.loc[0, 'Calinski-Harabasz']:.2f} {'✅ High' if comparison.loc[0, 'Calinski-Harabasz'] > 1000 else '⚠️ Medium'}
        """)
    
    with col2:
        st.info(f"""
        **Hierarchical Results:**
        - Silhouette: {hier_sil:.4f} {'✅ Good' if hier_sil > 0.3 else '⚠️ Fair'}
        - Davies-Bouldin: {hier_db:.4f} {'✅ Excellent' if hier_db < 1.0 else '⚠️ Good'}
        - Calinski-Harabasz: {comparison.loc[1, 'Calinski-Harabasz']:.2f} {'✅ High' if comparison.loc[1, 'Calinski-Harabasz'] > 1000 else '⚠️ Medium'}
        """)

# ===== PAGE 4: SESSION EXPLORER =====
elif page == "🔍 Session Explorer":
    st.header("🔍 Session Explorer")
    st.markdown("Filter and explore AI assistant sessions")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        cluster_filter = st.multiselect("Filter by Cluster:", 
                                         df['cluster_kmeans_name'].unique(),
                                         default=df['cluster_kmeans_name'].unique())
    
    with col2:
        if 'StudentLevel' in df.columns:
            student_filter = st.multiselect("Filter by Student Level:",
                                             df['StudentLevel'].unique(),
                                             default=df['StudentLevel'].unique())
        else:
            student_filter = []
    
    with col3:
        if 'TaskType' in df.columns:
            task_filter = st.multiselect("Filter by Task Type:",
                                          df['TaskType'].unique(),
                                          default=df['TaskType'].unique())
        else:
            task_filter = []
    
    min_satisfaction = st.slider("Minimum Satisfaction Rating:", 1.0, 5.0, 1.0, 0.1)
    
    # Filter data
    filtered = df[df['cluster_kmeans_name'].isin(cluster_filter)]
    if student_filter and 'StudentLevel' in df.columns:
        filtered = filtered[filtered['StudentLevel'].isin(student_filter)]
    if task_filter and 'TaskType' in df.columns:
        filtered = filtered[filtered['TaskType'].isin(task_filter)]
    filtered = filtered[filtered['SatisfactionRating'] >= min_satisfaction]
    
    st.success(f"✅ Found {len(filtered):,} sessions matching your criteria")
    
    # Display table
    display_cols = ['SessionLengthMin', 'TotalPrompts', 'SatisfactionRating', 'cluster_kmeans_name']
    if 'StudentLevel' in df.columns:
        display_cols.append('StudentLevel')
    if 'TaskType' in df.columns:
        display_cols.append('TaskType')
    
    st.dataframe(filtered[display_cols], use_container_width=True, height=500)
    
    # Download button
    csv = filtered.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Download Filtered Data (CSV)",
        data=csv,
        file_name='filtered_sessions.csv',
        mime='text/csv',
    )

# ===== PAGE 5: CUSTOM PREDICTION =====
elif page == "🎯 Custom Prediction":
    st.header("🎯 Predict User Cluster")
    st.markdown("Enter session details to predict which user segment it belongs to")
    
    col1, col2 = st.columns(2)
    
    with col1:
        session = st.number_input("Session Length (minutes):", 1, 120, 25)
        prompts = st.number_input("Total Prompts:", 1, 50, 8)
    
    with col2:
        satisfaction = st.slider("Satisfaction Rating:", 1.0, 5.0, 4.0, 0.1)
    
    if st.button("🔮 Predict Cluster", type="primary"):
        # Prepare features
        input_data = []
        for feat in features:
            if feat == 'SessionLengthMin':
                input_data.append(session)
            elif feat == 'TotalPrompts':
                input_data.append(prompts)
            elif feat == 'SatisfactionRating':
                input_data.append(satisfaction)
            elif feat == 'AI_AssistanceLevel':
                input_data.append(3)
            elif feat == 'EngagementLevel':
                input_data.append(prompts * 0.4 + 3 * 0.3 + satisfaction * 0.3)
            else:
                input_data.append(0)
        
        input_scaled = scaler.transform([input_data])
        pred = kmeans.predict(input_scaled)[0]
        cluster_name = cluster_names[pred]
        
        st.success(f"✅ Predicted Cluster: **{cluster_name}**")
        
        # Show cluster characteristics
        prof = profile.loc[pred]
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown(f"""
            ### {cluster_name} Characteristics:
            - **Avg Session:** {prof['SessionLengthMin']:.1f} min (yours: {session} min)
            - **Avg Prompts:** {prof['TotalPrompts']:.1f} (yours: {prompts})
            - **Avg Satisfaction:** {prof['SatisfactionRating']:.2f}/5 (yours: {satisfaction}/5)
            - **Total users in cluster:** {prof['count']:.0f} ({prof['pct']:.1f}%)
            """)
        
        with col2:
            # Recommendations
            if 'Power' in cluster_name:
                st.info("""
                💡 **Recommendations for Power Users:**
                - Provide advanced AI features
                - Show complex prompt examples
                - Offer premium tutorials
                - Enable longer context windows
                """)
            elif 'Explorer' in cluster_name:
                st.info("""
                💡 **Recommendations for Explorers:**
                - Show in-app guides
                - Highlight new features
                - Provide tips & tricks
                - Gamify learning experience
                """)
            elif 'Quick' in cluster_name:
                st.info("""
                💡 **Recommendations for Quick Helpers:**
                - Provide quick templates
                - Show keyboard shortcuts
                - Enable one-click actions
                - Minimize steps to solution
                """)
            else:
                st.info("""
                💡 **General Recommendations:**
                - Personalized onboarding
                - Tailored feature suggestions
                - Custom support approach
                """)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: gray;'>
    <p><b>AI Assistant Usage Clustering Analysis</b></p>
    <p>Perbandingan K-Means vs Hierarchical Clustering | Deep Learning Project</p>
    <p>© 2025</p>
</div>
""", unsafe_allow_html=True)
