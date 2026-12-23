import io
import base64
import json
import copy
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from flask import Flask, render_template, jsonify, request, Response
from matplotlib.patches import FancyArrowPatch

# モジュールの読み込み (PitchRisk, GA, Metrica モジュール)
import Metrica_IO as mio
import Metrica_Viz as mviz
import Metrica_Velocities as mvel
import Metrica_PitchControl as mpc
from PitchRisk import Pitch_Risk
import GA as ga

app = Flask(__name__)

# --- 1. Python 互換性対策パッチ ---
_orig_draw = FancyArrowPatch.draw
def _safe_draw(self, renderer, *args, **kwargs):
    try:
        _orig_draw(self, renderer, *args, **kwargs)
    except StopIteration:
        pass
FancyArrowPatch.draw = _safe_draw


# --- 2. データの初期化と前処理 ---
DATADIR = r'./data'  # ローカルの Metrica データパス
game_id = 2

events = mio.read_event_data(DATADIR, game_id)
tracking_home = mio.tracking_data(DATADIR, game_id, 'Home')
tracking_away = mio.tracking_data(DATADIR, game_id, 'Away')

tracking_home = mio.to_metric_coordinates(tracking_home)
tracking_away = mio.to_metric_coordinates(tracking_away)
events = mio.to_metric_coordinates(events)

tracking_home, tracking_away, events = mio.to_single_playing_direction(tracking_home, tracking_away, events)

tracking_home = mvel.calc_player_velocities(tracking_home, smoothing=True, filter_='moving_average')
tracking_away = mvel.calc_player_velocities(tracking_away, smoothing=True, filter_='moving_average')

params = mpc.default_model_params(3)
GK_numbers = [mio.find_goalkeeper(tracking_home), mio.find_goalkeeper(tracking_away)]

start_frame = int(events['Start Frame'].min())
end_frame = int(events['End Frame'].max())


# --- 3. Web ルーティング ---
@app.route('/')
def index():
    """指定フレーム分析モード（メイン画面）"""
    return render_template('index.html', start_frame=start_frame, end_frame=end_frame)


@app.route('/board')
def board():
    """自由配置モード画面"""
    return render_template('board.html')


@app.route('/plot/frame/<int:frame_id>')
def get_frame_plot(frame_id):
    """【指定フレーム分析】Pitch Risk ヒートマップ画像とリスク値を返却"""
    try:
        active_event_id = events[events['Start Frame'] <= frame_id].index.max()
        if pd.isna(active_event_id):
            active_event_id = int(events.index[0])
        else:
            active_event_id = int(active_event_id)

        event_team = events.at[active_event_id, 'Team'] # 攻撃チーム
        defending_team = 'Away' if event_team == 'Home' else 'Home'

        PPCF, xgrid, ygrid = mpc.generate_pitch_control_for_event(
            active_event_id, events, tracking_home, tracking_away, params, GK_numbers, 
            field_dimen=(106., 68.), n_grid_cells_x=106, offsides=True
        )

        pitch_risk_surface = Pitch_Risk(event_team, PPCF)
        total_risk = float(np.sum(pitch_risk_surface))

        event = events.loc[active_event_id]
        pass_frame = int(event['Start Frame'])

        fig, ax = mviz.plot_pitchcontrol_for_GA(
            event, tracking_home.loc[pass_frame], tracking_away.loc[pass_frame], 
            pitch_risk_surface, annotate=True
        )

        img_buf = io.BytesIO()
        plt.savefig(img_buf, format='png', bbox_inches='tight')
        img_buf.seek(0)
        img_base64 = base64.b64encode(img_buf.getvalue()).decode('utf-8')
        plt.close(fig)

        return jsonify({
            'status': 'success',
            'image': img_base64,
            'total_risk': total_risk,
            'event_id': active_event_id,
            'attacking_team': event_team,
            'defending_team': defending_team
        })

    except Exception as e:
        import traceback
        print(traceback.format_exc())
        return jsonify({'status': 'error', 'message': str(e)}), 500


@app.route('/optimize_stream/frame/<int:frame_id>')
def optimize_stream_frame(frame_id):
    """
    【指定フレーム分析】GA最適化の進捗状況をSSE配信
    描画: 修正後の最適位置へ移動 ＋ 元位置の点 ＋ 破線接続
    """
    def generate():
        try:
            active_event_id = events[events['Start Frame'] <= frame_id].index.max()
            if pd.isna(active_event_id):
                active_event_id = int(events.index[0])
            else:
                active_event_id = int(active_event_id)

            data = ga.xG_xA(phase=active_event_id)

            population = 10
            max_generation = 10
            total_max_eval = population * max_generation
            GA_GRID_SIZE = 50

            chroms = [ga.make_initial_chrom(n) for n in range(population)]
            best = [[0, 0] for _ in range(11)]
            
            original_val = ga.SUM_PitchRisk([[0, 0] for _ in range(11)], data, n_grid_cells_x=GA_GRID_SIZE)
            best_val = original_val

            total_eval_count = 0

            for generation_idx in range(max_generation):
                PR_LIST = []
                
                for ind_idx, x in enumerate(chroms):
                    risk = ga.SUM_PitchRisk(x, data, n_grid_cells_x=GA_GRID_SIZE)
                    PR_LIST.append(risk)
                    
                    total_eval_count += 1
                    progress = int((total_eval_count / total_max_eval) * 90)

                    msg = {
                        'type': 'progress',
                        'progress': progress,
                        'generation': generation_idx + 1,
                        'max_generation': max_generation,
                        'individual': ind_idx + 1,
                        'population': population,
                        'total_eval': total_eval_count,
                        'total_max_eval': total_max_eval
                    }
                    yield f"data: {json.dumps(msg)}\n\n"

                min_risk = min(PR_LIST)
                best_of_gen = chroms[PR_LIST.index(min_risk)]

                if best_val > min_risk:
                    best = best_of_gen
                    best_val = min_risk

                next_chroms = []
                weights = [max(PR_LIST) - x + 1e-5 for x in PR_LIST]
                while len(next_chroms) < population:
                    parents = ga.exec_roulette_wheel_selection(chroms, weights)
                    c = ga.make_next_chroms(parents, 0.3, 0.1) if hasattr(ga, 'make_next_chroms') else parents
                    next_chroms.extend(c)

                chroms = next_chroms[:population]

            msg = {
                'type': 'progress',
                'progress': 95,
                'message': '最適化ヒートマップ画像を生成中...'
            }
            yield f"data: {json.dumps(msg)}\n\n"

            event_team = data.event.Team
            defending_team = 'Away' if event_team == 'Home' else 'Home'

            # 元の配置を高解像度(106)で計算
            PPCF_orig = mpc.PitchControl_for_GA(
                data.event, data.tracking_home, data.tracking_away, 
                data.params, data.GK_numbers, [[0, 0] for _ in range(11)], 
                field_dimen=(106., 68.), n_grid_cells_x=106
            )
            orig_risk_surface = Pitch_Risk(event_team, PPCF_orig)
            final_original_risk = float(np.sum(orig_risk_surface))

            # 最適化後の配置を高解像度(106)で計算
            PPCF_opt = mpc.PitchControl_for_GA(
                data.event, data.tracking_home, data.tracking_away, 
                data.params, data.GK_numbers, best, field_dimen=(106., 68.), n_grid_cells_x=106
            )
            opt_risk_surface = Pitch_Risk(event_team, PPCF_opt)
            final_optimized_risk = float(np.sum(opt_risk_surface))

            # 守備選手データオブジェクトの座標を「最適化後の位置」へ上書き更新
            opt_tracking_home = data.tracking_home.copy()
            opt_tracking_away = data.tracking_away.copy()
            opt_tracking_defender = opt_tracking_home if defending_team == 'Home' else opt_tracking_away
            
            orig_positions = []
            def_x_cols = [c for c in opt_tracking_defender.index if c.startswith(defending_team) and c.endswith('_x') and not c.startswith('ball')]

            for i, col_x in enumerate(def_x_cols):
                if i < len(best):
                    r, theta = best[i]
                    col_y = col_x[:-1] + 'y'
                    ox = float(opt_tracking_defender[col_x])
                    oy = float(opt_tracking_defender[col_y])
                    orig_positions.append((ox, oy))
                    
                    if r > 0.05 and not np.isnan(ox) and not np.isnan(oy):
                        opt_tracking_defender[col_x] = ox + r * np.cos(theta)
                        opt_tracking_defender[col_y] = oy + r * np.sin(theta)

            # 選手が修正後の最適位置に移動した状態でプロットを描画
            fig, ax = mviz.plot_pitchcontrol_for_GA(
                data.event, opt_tracking_home, opt_tracking_away, 
                opt_risk_surface, annotate=True
            )

            ax_plot = plt.gca()
            player_color = 'red' if defending_team == 'Home' else 'blue'

            # 元の位置の点＋破線を重ね合わせて描画
            for i, col_x in enumerate(def_x_cols):
                if i < len(best) and i < len(orig_positions):
                    r, theta = best[i]
                    if r > 0.05:
                        orig_x, orig_y = orig_positions[i]
                        col_y = col_x[:-1] + 'y'
                        new_x = opt_tracking_defender[col_x]
                        new_y = opt_tracking_defender[col_y]

                        if not np.isnan(orig_x) and not np.isnan(orig_y):
                            ax_plot.plot(orig_x, orig_y, marker='o', markersize=4, color=player_color, alpha=0.6, zorder=5)
                            ax_plot.plot([orig_x, new_x], [orig_y, new_y], color='black', linestyle='--', linewidth=1.2, alpha=0.8, zorder=4)

            img_buf = io.BytesIO()
            plt.savefig(img_buf, format='png', bbox_inches='tight')
            img_buf.seek(0)
            img_base64 = base64.b64encode(img_buf.getvalue()).decode('utf-8')
            plt.close(fig)

            result = {
                'type': 'complete',
                'status': 'success',
                'progress': 100,
                'image': img_base64,
                'original_risk': final_original_risk,
                'optimized_risk': final_optimized_risk,
                'defending_team': defending_team
            }
            yield f"data: {json.dumps(result)}\n\n"

        except Exception as e:
            import traceback
            print(traceback.format_exc())
            err_msg = {'type': 'error', 'status': 'error', 'message': str(e)}
            yield f"data: {json.dumps(err_msg)}\n\n"

    return Response(generate(), mimetype='text/event-stream')


def build_custom_data(payload):
    """自由配置モードの入力JSONから ga.xG_xA 互換データオブジェクトを動的生成"""
    home_data = payload.get('home_players', [])
    away_data = payload.get('away_players', [])
    ball_data = payload.get('ball', [0.0, 0.0, 0.0, 0.0])
    attacking_team = payload.get('attacking_team', 'Away')

    active_event_id = int(events.index[0])
    event_frame = int(events.at[active_event_id, 'Start Frame'])

    custom_tracking_home = tracking_home.copy()
    custom_tracking_away = tracking_away.copy()

    events_custom = events.copy()
    events_custom.at[active_event_id, 'Team'] = attacking_team
    events_custom.at[active_event_id, 'Start Frame'] = event_frame
    events_custom.at[active_event_id, 'Start X'] = float(ball_data[0])
    events_custom.at[active_event_id, 'Start Y'] = float(ball_data[1])

    home_x_cols = [c for c in custom_tracking_home.columns if c.endswith('_x') and not c.startswith('ball')]
    away_x_cols = [c for c in custom_tracking_away.columns if c.endswith('_x') and not c.startswith('ball')]

    for col_x in home_x_cols:
        prefix = col_x[:-1]
        custom_tracking_home.at[event_frame, col_x] = np.nan
        custom_tracking_home.at[event_frame, prefix + 'y'] = np.nan
        if prefix + 'vx' in custom_tracking_home.columns:
            custom_tracking_home.at[event_frame, prefix + 'vx'] = 0.0
            custom_tracking_home.at[event_frame, prefix + 'vy'] = 0.0
            custom_tracking_home.at[event_frame, prefix + 'speed'] = 0.0

    for col_x in away_x_cols:
        prefix = col_x[:-1]
        custom_tracking_away.at[event_frame, col_x] = np.nan
        custom_tracking_away.at[event_frame, prefix + 'y'] = np.nan
        if prefix + 'vx' in custom_tracking_away.columns:
            custom_tracking_away.at[event_frame, prefix + 'vx'] = 0.0
            custom_tracking_away.at[event_frame, prefix + 'vy'] = 0.0
            custom_tracking_away.at[event_frame, prefix + 'speed'] = 0.0

    for idx, p in enumerate(home_data):
        if idx < len(home_x_cols):
            col_x = home_x_cols[idx]
            prefix = col_x[:-1]
            vx = float(p.get('vx', 0.0))
            vy = float(p.get('vy', 0.0))
            custom_tracking_home.at[event_frame, col_x] = float(p['x'])
            custom_tracking_home.at[event_frame, prefix + 'y'] = float(p['y'])
            if prefix + 'vx' in custom_tracking_home.columns:
                custom_tracking_home.at[event_frame, prefix + 'vx'] = vx
                custom_tracking_home.at[event_frame, prefix + 'vy'] = vy
                custom_tracking_home.at[event_frame, prefix + 'speed'] = np.sqrt(vx**2 + vy**2)

    for idx, p in enumerate(away_data):
        if idx < len(away_x_cols):
            col_x = away_x_cols[idx]
            prefix = col_x[:-1]
            vx = float(p.get('vx', 0.0))
            vy = float(p.get('vy', 0.0))
            custom_tracking_away.at[event_frame, col_x] = float(p['x'])
            custom_tracking_away.at[event_frame, prefix + 'y'] = float(p['y'])
            if prefix + 'vx' in custom_tracking_away.columns:
                custom_tracking_away.at[event_frame, prefix + 'vx'] = vx
                custom_tracking_away.at[event_frame, prefix + 'vy'] = vy
                custom_tracking_away.at[event_frame, prefix + 'speed'] = np.sqrt(vx**2 + vy**2)

    custom_tracking_home.at[event_frame, 'ball_x'] = float(ball_data[0])
    custom_tracking_home.at[event_frame, 'ball_y'] = float(ball_data[1])
    custom_tracking_away.at[event_frame, 'ball_x'] = float(ball_data[0])
    custom_tracking_away.at[event_frame, 'ball_y'] = float(ball_data[1])

    data = ga.xG_xA(phase=active_event_id)
    data.event = events_custom.loc[active_event_id]
    data.tracking_home = custom_tracking_home.loc[event_frame].copy()
    data.tracking_away = custom_tracking_away.loc[event_frame].copy()

    return data, events_custom, active_event_id, event_frame


@app.route('/optimize_custom_stream', methods=['POST'])
def optimize_custom_stream():
    """
    【自由配置モード】GAポジショニング最適化のSSE配信 (board.html用)
    描画: 修正後の最適位置へ移動 ＋ 元位置の点 ＋ 破線接続
    """
    payload = request.get_json()
    
    def generate():
        try:
            data, events_custom, active_event_id, event_frame = build_custom_data(payload)

            population = 10
            max_generation = 10
            total_max_eval = population * max_generation
            GA_GRID_SIZE = 50

            chroms = [ga.make_initial_chrom(n) for n in range(population)]
            best = [[0, 0] for _ in range(11)]
            
            original_val = ga.SUM_PitchRisk([[0, 0] for _ in range(11)], data, n_grid_cells_x=GA_GRID_SIZE)
            best_val = original_val

            total_eval_count = 0

            for generation_idx in range(max_generation):
                PR_LIST = []
                
                for ind_idx, x in enumerate(chroms):
                    risk = ga.SUM_PitchRisk(x, data, n_grid_cells_x=GA_GRID_SIZE)
                    PR_LIST.append(risk)
                    
                    total_eval_count += 1
                    progress = int((total_eval_count / total_max_eval) * 90)

                    msg = {
                        'type': 'progress',
                        'progress': progress,
                        'generation': generation_idx + 1,
                        'max_generation': max_generation,
                        'individual': ind_idx + 1,
                        'population': population,
                        'total_eval': total_eval_count,
                        'total_max_eval': total_max_eval
                    }
                    yield f"data: {json.dumps(msg)}\n\n"

                min_risk = min(PR_LIST)
                best_of_gen = chroms[PR_LIST.index(min_risk)]

                if best_val > min_risk:
                    best = best_of_gen
                    best_val = min_risk

                next_chroms = []
                weights = [max(PR_LIST) - x + 1e-5 for x in PR_LIST]
                while len(next_chroms) < population:
                    parents = ga.exec_roulette_wheel_selection(chroms, weights)
                    c = ga.make_next_chroms(parents, 0.3, 0.1) if hasattr(ga, 'make_next_chroms') else parents
                    next_chroms.extend(c)

                chroms = next_chroms[:population]

            msg = {
                'type': 'progress',
                'progress': 95,
                'message': '最適化ヒートマップ画像を生成中...'
            }
            yield f"data: {json.dumps(msg)}\n\n"

            event_team = data.event.Team
            defending_team = 'Away' if event_team == 'Home' else 'Home'

            # 元の配置を高解像度(106)で計算
            PPCF_orig = mpc.PitchControl_for_GA(
                data.event, data.tracking_home, data.tracking_away, 
                data.params, data.GK_numbers, [[0, 0] for _ in range(11)], 
                field_dimen=(106., 68.), n_grid_cells_x=106
            )
            orig_risk_surface = Pitch_Risk(event_team, PPCF_orig)
            final_original_risk = float(np.sum(orig_risk_surface))

            # 最適化後の配置を高解像度(106)で計算
            PPCF_opt = mpc.PitchControl_for_GA(
                data.event, data.tracking_home, data.tracking_away, 
                data.params, data.GK_numbers, best, field_dimen=(106., 68.), n_grid_cells_x=106
            )
            opt_risk_surface = Pitch_Risk(event_team, PPCF_opt)
            final_optimized_risk = float(np.sum(opt_risk_surface))

            # 守備選手データオブジェクトの座標を「最適化後の位置」へ上書き更新
            opt_tracking_home = data.tracking_home.copy()
            opt_tracking_away = data.tracking_away.copy()
            opt_tracking_defender = opt_tracking_home if defending_team == 'Home' else opt_tracking_away
            
            orig_positions = []
            def_x_cols = [c for c in opt_tracking_defender.index if c.startswith(defending_team) and c.endswith('_x') and not c.startswith('ball')]

            for i, col_x in enumerate(def_x_cols):
                if i < len(best):
                    r, theta = best[i]
                    col_y = col_x[:-1] + 'y'
                    ox = float(opt_tracking_defender[col_x])
                    oy = float(opt_tracking_defender[col_y])
                    orig_positions.append((ox, oy))
                    
                    if r > 0.05 and not np.isnan(ox) and not np.isnan(oy):
                        opt_tracking_defender[col_x] = ox + r * np.cos(theta)
                        opt_tracking_defender[col_y] = oy + r * np.sin(theta)

            # 選手が修正後の最適位置に移動した状態でプロットを描画
            fig, ax = mviz.plot_pitchcontrol_for_GA(
                data.event, opt_tracking_home, opt_tracking_away, 
                opt_risk_surface, annotate=True
            )

            ax_plot = plt.gca()
            player_color = 'red' if defending_team == 'Home' else 'blue'

            # 元の位置の点＋破線を重ね合わせて描画
            for i, col_x in enumerate(def_x_cols):
                if i < len(best) and i < len(orig_positions):
                    r, theta = best[i]
                    if r > 0.05:
                        orig_x, orig_y = orig_positions[i]
                        col_y = col_x[:-1] + 'y'
                        new_x = opt_tracking_defender[col_x]
                        new_y = opt_tracking_defender[col_y]

                        if not np.isnan(orig_x) and not np.isnan(orig_y):
                            ax_plot.plot(orig_x, orig_y, marker='o', markersize=4, color=player_color, alpha=0.6, zorder=5)
                            ax_plot.plot([orig_x, new_x], [orig_y, new_y], color='black', linestyle='--', linewidth=1.2, alpha=0.8, zorder=4)

            img_buf = io.BytesIO()
            plt.savefig(img_buf, format='png', bbox_inches='tight')
            img_buf.seek(0)
            img_base64 = base64.b64encode(img_buf.getvalue()).decode('utf-8')
            plt.close(fig)

            result = {
                'type': 'complete',
                'status': 'success',
                'progress': 100,
                'image': img_base64,
                'original_risk': final_original_risk,
                'optimized_risk': final_optimized_risk,
                'defending_team': defending_team
            }
            yield f"data: {json.dumps(result)}\n\n"

        except Exception as e:
            import traceback
            print(traceback.format_exc())
            err_msg = {'type': 'error', 'status': 'error', 'message': str(e)}
            yield f"data: {json.dumps(err_msg)}\n\n"

    return Response(generate(), mimetype='text/event-stream')


@app.route('/calculate_custom', methods=['POST'])
def calculate_custom():
    """【自由配置モード】ユーザー配置データを受け取り Pitch Risk を計算"""
    try:
        data = request.get_json()

        home_data = data.get('home_players', [])
        away_data = data.get('away_players', [])
        ball_data = data.get('ball', [0.0, 0.0, 0.0, 0.0])

        attacking_team = data.get('attacking_team', 'Away')
        defending_team = 'Home' if attacking_team == 'Away' else 'Away'

        target_data = home_data if attacking_team == 'Home' else away_data
        if len(target_data) == 0:
            return jsonify({'status': 'error', 'message': f'{attacking_team} チームの有効な選手がピッチ上に存在しません。'}), 400

        active_event_id = int(events.index[0])
        event_frame = int(events.at[active_event_id, 'Start Frame'])

        custom_tracking_home = tracking_home.copy()
        custom_tracking_away = tracking_away.copy()

        events_custom = events.copy()
        events_custom.at[active_event_id, 'Team'] = attacking_team
        events_custom.at[active_event_id, 'Start Frame'] = event_frame
        events_custom.at[active_event_id, 'Start X'] = float(ball_data[0])
        events_custom.at[active_event_id, 'Start Y'] = float(ball_data[1])

        home_x_cols = [c for c in custom_tracking_home.columns if c.endswith('_x') and not c.startswith('ball')]
        away_x_cols = [c for c in custom_tracking_away.columns if c.endswith('_x') and not c.startswith('ball')]

        for col_x in home_x_cols:
            prefix = col_x[:-1]
            custom_tracking_home.at[event_frame, col_x] = np.nan
            custom_tracking_home.at[event_frame, prefix + 'y'] = np.nan
            if prefix + 'vx' in custom_tracking_home.columns:
                custom_tracking_home.at[event_frame, prefix + 'vx'] = 0.0
                custom_tracking_home.at[event_frame, prefix + 'vy'] = 0.0
                custom_tracking_home.at[event_frame, prefix + 'speed'] = 0.0

        for col_x in away_x_cols:
            prefix = col_x[:-1]
            custom_tracking_away.at[event_frame, col_x] = np.nan
            custom_tracking_away.at[event_frame, prefix + 'y'] = np.nan
            if prefix + 'vx' in custom_tracking_away.columns:
                custom_tracking_away.at[event_frame, prefix + 'vx'] = 0.0
                custom_tracking_away.at[event_frame, prefix + 'vy'] = 0.0
                custom_tracking_away.at[event_frame, prefix + 'speed'] = 0.0

        for idx, p in enumerate(home_data):
            if idx < len(home_x_cols):
                col_x = home_x_cols[idx]
                prefix = col_x[:-1]
                vx = float(p.get('vx', 0.0))
                vy = float(p.get('vy', 0.0))
                custom_tracking_home.at[event_frame, col_x] = float(p['x'])
                custom_tracking_home.at[event_frame, prefix + 'y'] = float(p['y'])
                if prefix + 'vx' in custom_tracking_home.columns:
                    custom_tracking_home.at[event_frame, prefix + 'vx'] = vx
                    custom_tracking_home.at[event_frame, prefix + 'vy'] = vy
                    custom_tracking_home.at[event_frame, prefix + 'speed'] = np.sqrt(vx**2 + vy**2)

        for idx, p in enumerate(away_data):
            if idx < len(away_x_cols):
                col_x = away_x_cols[idx]
                prefix = col_x[:-1]
                vx = float(p.get('vx', 0.0))
                vy = float(p.get('vy', 0.0))
                custom_tracking_away.at[event_frame, col_x] = float(p['x'])
                custom_tracking_away.at[event_frame, prefix + 'y'] = float(p['y'])
                if prefix + 'vx' in custom_tracking_away.columns:
                    custom_tracking_away.at[event_frame, prefix + 'vx'] = vx
                    custom_tracking_away.at[event_frame, prefix + 'vy'] = vy
                    custom_tracking_away.at[event_frame, prefix + 'speed'] = np.sqrt(vx**2 + vy**2)

        custom_tracking_home.at[event_frame, 'ball_x'] = float(ball_data[0])
        custom_tracking_home.at[event_frame, 'ball_y'] = float(ball_data[1])
        custom_tracking_away.at[event_frame, 'ball_x'] = float(ball_data[0])
        custom_tracking_away.at[event_frame, 'ball_y'] = float(ball_data[1])

        PPCF, xgrid, ygrid = mpc.generate_pitch_control_for_event(
            active_event_id, events_custom, custom_tracking_home, custom_tracking_away, 
            params, GK_numbers, field_dimen=(106., 68.), n_grid_cells_x=106, offsides=True
        )

        pitch_risk_surface = Pitch_Risk(attacking_team, PPCF)
        total_risk = float(np.sum(pitch_risk_surface))

        fig, ax = mviz.plot_pitchcontrol_for_GA(
            events_custom.loc[active_event_id], 
            custom_tracking_home.loc[event_frame], 
            custom_tracking_away.loc[event_frame], 
            pitch_risk_surface, 
            include_player_velocities=True,
            annotate=True
        )

        img_buf = io.BytesIO()
        plt.savefig(img_buf, format='png', bbox_inches='tight')
        img_buf.seek(0)
        img_base64 = base64.b64encode(img_buf.getvalue()).decode('utf-8')
        plt.close(fig)

        return jsonify({
            'status': 'success',
            'image': img_base64,
            'total_risk': total_risk,
            'attacking_team': attacking_team,
            'defending_team': defending_team
        })

    except Exception as e:
        import traceback
        print(traceback.format_exc())
        return jsonify({'status': 'error', 'message': str(e)}), 500


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)