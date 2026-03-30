import os
import json
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

st.set_page_config(page_title='synthetic respondents', layout='wide')

st.sidebar.title('settings')
api_key = st.sidebar.text_input('api key', value=os.environ.get('OPENAI_API_KEY', ''), type='password')
if api_key:
    os.environ['OPENAI_API_KEY'] = api_key

base_url = st.sidebar.text_input('base url', value=os.environ.get('OPENAI_BASE_URL', ''))
if base_url:
    os.environ['OPENAI_BASE_URL'] = base_url

model_name = st.sidebar.text_input('model', value=os.environ.get('MODEL_NAME', 'gpt-4o-mini'))
if model_name:
    os.environ['MODEL_NAME'] = model_name

data_file = st.sidebar.text_input('data file', value='set 2/itmo_qa (3) - 8000 респондентов.xlsx')
schema_path = 'configs/survey_schema.yaml'

DATA_DIR = 'data'
os.makedirs(DATA_DIR, exist_ok=True)
POPULATION_FILE = os.path.join(DATA_DIR, 'synthetic_population.jsonl')
SURVEY_FILE = os.path.join(DATA_DIR, 'survey_results.json')
SCENARIO_FILE = os.path.join(DATA_DIR, 'scenario_results.json')


def load_personas(filepath):
    from src.schema import PersonaProfile
    personas = []
    if os.path.exists(filepath):
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    personas.append(PersonaProfile.model_validate_json(line))
    return personas


def load_results(filepath):
    if os.path.exists(filepath):
        with open(filepath, 'r', encoding='utf-8') as f:
            return json.load(f)
    return None


def load_survey_schema():
    from src.schema import load_schema
    return load_schema(schema_path)


tab1, tab2, tab3, tab4 = st.tabs(['real data', 'generate', 'survey', 'evaluate'])

with tab1:
    st.header('real data')
    if not os.path.exists(data_file):
        st.warning(f'file {data_file} not found')
    else:
        from src.data_loader import DataLoader
        loader = DataLoader(data_file)
        summary = loader.get_demographic_summary()
        col1, col2, col3 = st.columns(3)
        col1.metric('total', summary['total'])
        col2.metric('avg age', f"{summary['age_mean']:.1f}")
        col3.metric('std age', f"{summary['age_std']:.1f}")

        gender_df = pd.DataFrame(list(summary['gender_dist'].items()), columns=['gender', 'count'])
        st.plotly_chart(px.pie(gender_df, values='count', names='gender'), use_container_width=True)

with tab2:
    st.header('generate population')
    n_personas = st.slider('number of profiles', 10, 1000, 200, 10)

    if st.button('generate', type='primary'):
        if not os.path.exists(data_file):
            st.error(f'data file not found: {data_file}')
        else:
            from src.data_loader import DataLoader
            from src.generator import generate_population_archetypes
            loader = DataLoader(data_file)
            df = loader.get_joint_distribution()
            progress = st.progress(0)
            status = st.empty()

            def on_progress(cur, total, p):
                progress.progress(cur / total)
                status.text(f'generating: {cur}/{total}')

            with st.spinner('generating...'):
                results = generate_population_archetypes(df, n=n_personas, output_file=POPULATION_FILE, progress_callback=on_progress)
            st.success(f'created {len(results)} profiles')

    personas = load_personas(POPULATION_FILE)
    if personas:
        st.subheader(f'loaded {len(personas)} profiles')
        demo_data = [{'id': p.persona_id[:8], 'age': p.demographics.age, 'gender': p.demographics.gender, 'archetype': p.archetype_id} for p in personas]
        st.dataframe(pd.DataFrame(demo_data), height=300)

        st.subheader('sample narratives')
        for p in personas[:3]:
            with st.expander(f'{p.demographics.gender}, {p.demographics.age}, {p.archetype_id}'):
                st.write(p.narrative)
                st.json(p.behaviors)

with tab3:
    st.header('survey')
    personas = load_personas(POPULATION_FILE)
    if not personas:
        st.warning('generate population first')
    else:
        n_survey = st.slider('how many', 1, len(personas), min(50, len(personas)))

        use_scenario = st.checkbox('use scenario')
        scenario_text = ''
        if use_scenario:
            scenario_text = st.text_area('scenario', value='в городе запускается новый цифровой сервис умный помощник горожанина', height=100)

        output_file = SCENARIO_FILE if use_scenario else SURVEY_FILE

        if st.button('run survey', type='primary'):
            from src.simulator import Simulator
            from src.priors import compute_real_priors, priors_to_text
            from src.data_loader import DataLoader

            loader = DataLoader(data_file)
            real_answers = loader.get_baseline_answers()
            schema = load_survey_schema()
            priors = compute_real_priors(real_answers, schema)
            priors_text = priors_to_text(priors)

            sim = Simulator(schema_path)
            progress = st.progress(0)

            results = []
            for i, p in enumerate(personas[:n_survey]):
                ans = sim.survey_one(p, priors_text=priors_text, scenario=scenario_text)
                results.append(ans)
                progress.progress((i + 1) / n_survey)

            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            st.success(f'surveyed {len(results)} personas -> {output_file}')

        results = load_results(output_file)
        if results:
            st.subheader(f'results from {output_file}')
            survey_schema = load_survey_schema()
            for q in survey_schema.questions:
                st.markdown(f'**{q.question_id}: {q.text[:60]}...**')
                option_counts = {opt.id: 0 for opt in q.options}
                for r in results:
                    for sid in r.get(q.question_id, []):
                        if sid in option_counts:
                            option_counts[sid] += 1
                chart_data = pd.DataFrame([{'option': f'{opt.id}', 'share': option_counts[opt.id] / len(results)} for opt in q.options])
                fig = px.bar(chart_data, x='share', y='option', orientation='h', height=max(200, len(q.options) * 25))
                fig.update_layout(xaxis_range=[0, 1])
                st.plotly_chart(fig, use_container_width=True)

with tab4:
    st.header('evaluate')

    col1, col2 = st.columns(2)
    with col1:
        compare_mode = st.radio('compare', ['real vs synthetic', 'baseline vs scenario'])
    
    if compare_mode == 'real vs synthetic':
        results = load_results(SURVEY_FILE)
        if not results:
            st.warning('run survey first (without scenario)')
        elif not os.path.exists(data_file):
            st.warning('data file not found')
        else:
            from src.data_loader import DataLoader
            from src.evaluator import Evaluator
            loader = DataLoader(data_file)
            real_answers = loader.get_baseline_answers()
            ev = Evaluator(schema_path)
            real_agg = ev.aggregate_answers(real_answers)
            synth_agg = ev.aggregate_answers(results)
            survey_schema = load_survey_schema()

            metrics = []
            for q in survey_schema.questions:
                qid = q.question_id
                option_ids = [opt.id for opt in q.options]
                tvd = ev.compute_tvd(real_agg.get(qid, {}), synth_agg.get(qid, {}), option_ids)
                metrics.append({'question': qid, 'tvd': f'{tvd:.3f}'})

                real_vals = [real_agg.get(qid, {}).get(oid, 0) for oid in option_ids]
                synth_vals = [synth_agg.get(qid, {}).get(oid, 0) for oid in option_ids]
                fig = go.Figure()
                fig.add_trace(go.Bar(name='real', x=option_ids, y=real_vals, marker_color='#4C72B0'))
                fig.add_trace(go.Bar(name='synthetic', x=option_ids, y=synth_vals, marker_color='#DD8452'))
                fig.update_layout(title=f'{qid} tvd: {tvd:.3f}', barmode='group', yaxis_range=[0, 1], height=350)
                st.plotly_chart(fig, use_container_width=True)

            st.subheader('summary')
            st.table(pd.DataFrame(metrics))

    else:
        base_results = load_results(SURVEY_FILE)
        scen_results = load_results(SCENARIO_FILE)
        if not base_results:
            st.warning('run baseline survey first (without scenario)')
        elif not scen_results:
            st.warning('run scenario survey (with scenario checkbox)')
        else:
            from src.evaluator import Evaluator
            ev = Evaluator(schema_path)
            base_agg = ev.aggregate_answers(base_results)
            scen_agg = ev.aggregate_answers(scen_results)
            survey_schema = load_survey_schema()

            st.subheader('scenario impact')
            for q in survey_schema.questions:
                qid = q.question_id
                option_ids = [opt.id for opt in q.options]
                tvd = ev.compute_tvd(base_agg.get(qid, {}), scen_agg.get(qid, {}), option_ids)

                base_vals = [base_agg.get(qid, {}).get(oid, 0) for oid in option_ids]
                scen_vals = [scen_agg.get(qid, {}).get(oid, 0) for oid in option_ids]
                diff_vals = [s - b for s, b in zip(scen_vals, base_vals)]

                fig = go.Figure()
                fig.add_trace(go.Bar(name='baseline', x=option_ids, y=base_vals, marker_color='#4C72B0'))
                fig.add_trace(go.Bar(name='scenario', x=option_ids, y=scen_vals, marker_color='#C44E52'))
                fig.update_layout(title=f'{qid} tvd: {tvd:.3f}', barmode='group', yaxis_range=[0, 1], height=350)
                st.plotly_chart(fig, use_container_width=True)

                colors = ['green' if d >= 0 else 'red' for d in diff_vals]
                fig_delta = go.Figure()
                fig_delta.add_trace(go.Bar(x=option_ids, y=diff_vals, marker_color=colors))
                fig_delta.update_layout(title=f'{qid} delta (scenario - baseline)', height=250)
                st.plotly_chart(fig_delta, use_container_width=True)
