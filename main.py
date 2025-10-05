# sprt_analyzer_app_v2.py
# SPRT Analyzer 2.0 — PyQt6 app com dark mode, sliders interativos (preview em tempo real),
# janela de explicações e compatível com PyInstaller.
#
# Salve como sprt_analyzer_app_v2.py e rode:
#   python sprt_analyzer_app_v2.py
#
# Requer: PyQt6, numpy, scipy, matplotlib, qdarkstyle (qdarkstyle opcional)
#
# Observações:
# - O preview em tempo real usa uma simulação reduzida (preview_players) para ser responsivo.
# - O botão "Rodar Simulação (completa)" faz a simulação com o N definido.
# - Use pyinstaller --onefile --windowed sprt_analyzer_app_v2.py para gerar .exe.

import sys, math, datetime, csv
import numpy as np
from scipy.stats import binom

from PyQt6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QSlider, QSpinBox, QCheckBox, QFileDialog, QMessageBox, QGroupBox,
    QDialog, QTextEdit, QFormLayout, QLineEdit
)
from PyQt6.QtCore import Qt, QTimer

# matplotlib Qt6 backend
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
import matplotlib.pyplot as plt

# dark theme (opcional)
try:
    import qdarkstyle
except Exception:
    qdarkstyle = None

# ---------------------------
# Estatística / Lógica
# ---------------------------

def encontrar_n_minimo(alpha, power_target, p0, p1, max_n=500):
    """Busca menor n e c para teste binomial que atendam alpha e poder."""
    for n in range(5, max_n+1):
        for c in range(n+1):
            fp = binom.sf(c-1, n, p0)  # P(X>=c | p0)
            if fp <= alpha:
                poder = 1 - binom.cdf(c-1, n, p1)
                if poder >= power_target:
                    return n, c, fp, poder
    return None, None, None, None

def sprt_single_decision(is_cheater, p0, p1, A, B, max_jogadas=200):
    """Executa SPRT para um jogador e retorna (decision_str, jogadas)."""
    S = 0.0
    p_real = p1 if is_cheater else p0
    log_cara = math.log(p1 / p0)
    log_coroa = math.log((1 - p1) / (1 - p0))
    for n in range(1, max_jogadas + 1):
        if np.random.rand() < p_real:
            S += log_cara
        else:
            S += log_coroa
        if S >= B:
            return 'trapaceiro', n
        if S <= A:
            return 'limpo', n
    return ('trapaceiro' if S > 0 else 'limpo'), max_jogadas

def simular_experimento(num_players, fraud_rate, p0, p1, alpha, beta, max_jogadas=200, max_n_search=500):
    """Roda simulação comparativa: teste fixo (acha n,c) vs SPRT."""
    n_opt, c_opt, fp_theor, power_theor = encontrar_n_minimo(alpha, 1-beta, p0, p1, max_n=max_n_search)
    if n_opt is None:
        raise RuntimeError("Não foi possível encontrar (n,c) até max_n_search com os parâmetros dados.")

    A = math.log(beta / (1 - alpha))
    B = math.log((1 - beta) / alpha)
    is_cheater = np.random.rand(num_players) < fraud_rate

    resultados_fixo = []
    resultados_sprt = []

    for i in range(num_players):
        p = p1 if is_cheater[i] else p0
        caras = np.sum(np.random.rand(n_opt) < p)
        accused_fixed = caras >= c_opt
        resultados_fixo.append((accused_fixed, n_opt, int(caras)))

        dec_sprt, jogs = sprt_single_decision(is_cheater[i], p0, p1, A, B, max_jogadas=max_jogadas)
        accused_sprt = (dec_sprt == 'trapaceiro')
        resultados_sprt.append((accused_sprt, jogs))

    def avaliar(resultados, is_cheater):
        acus = np.array([r[0] for r in resultados])
        jogs = np.array([r[1] for r in resultados])
        tp = int(np.sum(acus & is_cheater))
        fp = int(np.sum(acus & ~is_cheater))
        tn = int(np.sum(~acus & ~is_cheater))
        fn = int(np.sum(~acus & is_cheater))
        taxa_fp = fp / max(1, np.sum(~is_cheater))
        taxa_tp = tp / max(1, np.sum(is_cheater))
        precisao = tp / max(1, (tp + fp))
        acuracia = (tp + tn) / len(is_cheater)
        media_jogadas = float(np.mean(jogs))
        return {
            'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn,
            'taxa_fp': taxa_fp, 'taxa_tp': taxa_tp,
            'precisao': precisao, 'acuracia': acuracia,
            'media_jogadas': media_jogadas, 'jogadas_array': jogs
        }

    stats_fixo = avaliar(resultados_fixo, is_cheater)
    stats_sprt = avaliar(resultados_sprt, is_cheater)

    return {
        'n_opt': n_opt, 'c_opt': c_opt, 'fp_theoretical': fp_theor, 'power_theoretical': power_theor,
        'stats_fixo': stats_fixo, 'stats_sprt': stats_sprt,
        'is_cheater_array': is_cheater,
        'resultados_fixo': resultados_fixo, 'resultados_sprt': resultados_sprt
    }

# ---------------------------
# UI (PyQt6) com sliders e preview em tempo real
# ---------------------------

class ExplanationDialog(QDialog):
    """Janela com explicações detalhadas — amigável e didática."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Explicações — SPRT Analyzer")
        self.setMinimumSize(600, 480)
        txt = QTextEdit(self)
        txt.setReadOnly(True)
        html = """
        <h2>O que este app faz</h2>
        <p>Compara dois métodos para detectar jogadores que <b>viciam</b> uma moeda:</p>
        <ol>
          <li><b>Teste Fixo:</b> escolhe um número <b>n</b> de jogadas e um limiar <b>c</b>.
              Se o jogador obtiver ≥ c caras em n jogadas, é acusado.
              O par (n,c) é calculado para atender o <b>Alpha</b> (FP máximo) e o <b>Poder</b>.</li>
          <li><b>SPRT (Wald):</b> teste sequencial que atualiza a evidência a cada jogada
              e para assim que tiver confiança suficiente. Em média exige menos jogadas.</li>
        </ol>
        <h3>Termos rápidos</h3>
        <ul>
          <li><b>FP (Falso Positivo):</b> chance de acusar um jogador justo (inocente).</li>
          <li><b>Poder (1 - Beta):</b> probabilidade de detectar um trapaceiro verdadeiro.</li>
          <li><b>Precisão:</b> dentre as acusações, proporção que são corretas.</li>
          <li><b>Média de jogadas (SPRT):</b> número médio de lançamentos até decisão.</li>
        </ul>
        <h3>Como usar</h3>
        <p>Use os <b>sliders</b> para ajustar Alpha, Beta, p0, p1 e taxa de fraude. O preview
        atualiza automaticamente (simulação reduzida) ao mover os sliders. Para rodar a
        simulação completa, ajuste <i>N jogadores</i> e clique em <b>Rodar Simulação (completa)</b>.</p>
        <p>Se algo der errado ao empacotar com PyInstaller, rode sem --windowed para ver o erro.</p>
        """
        txt.setHtml(html)
        layout = QVBoxLayout()
        layout.addWidget(txt)
        self.setLayout(layout)

class SPRTAnalyzerUI(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("SPRT Analyzer — v2 (interactive preview)")
        self.setMinimumSize(1100, 720)
        self.preview_debounce_ms = 300  # debounce ao mover slider
        self.preview_players = 200      # simulação rápida para preview
        self._build_ui()
        self.last_result = None
        self._preview_timer = QTimer()
        self._preview_timer.setSingleShot(True)
        self._preview_timer.timeout.connect(self._do_preview)

    def _build_ui(self):
        # layout principal
        main = QHBoxLayout(self)

        # painel esquerdo: controles
        left = QVBoxLayout()
        params_box = QGroupBox("Controles rápidos (arraste os sliders para ver preview)")
        params_layout = QFormLayout()

        # sliders precisam mapear floats -> ints (0..1000 ou 0..100)
        def make_slider(minv, maxv, init, step_int=1):
            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setRange(minv, maxv)
            slider.setSingleStep(step_int)
            slider.setValue(init)
            return slider

        # Alpha (0.001 .. 0.2) mapeado para 1..200 (dividido por 1000)
        self.alpha_slider = make_slider(1, 200, int(0.05*1000))
        self.alpha_label = QLabel("Alpha (FP max): 0.050")
        self.alpha_slider.valueChanged.connect(self._on_slider_changed)

        # Beta (0.001 .. 0.5) -> 1..500
        self.beta_slider = make_slider(1, 500, int(0.20*1000))
        self.beta_label = QLabel("Beta (FN max): 0.200")
        self.beta_slider.valueChanged.connect(self._on_slider_changed)

        # p0 (0.01 .. 0.99) -> 1..99 (x100)
        self.p0_slider = make_slider(1, 99, int(0.5*100))
        self.p0_label = QLabel("p0 (moeda justa): 0.50")
        self.p0_slider.valueChanged.connect(self._on_slider_changed)

        # p1 (0.01 .. 0.99)
        self.p1_slider = make_slider(1, 99, int(0.75*100))
        self.p1_label = QLabel("p1 (trapaceiro): 0.75")
        self.p1_slider.valueChanged.connect(self._on_slider_changed)

        # fraud rate (0..1) -> 0..100
        self.fraud_slider = make_slider(0, 100, int(0.50*100))
        self.fraud_label = QLabel("Taxa de trapaceiros: 50%")
        self.fraud_slider.valueChanged.connect(self._on_slider_changed)

        # N jogadores (full run) - spinbox
        self.n_spin = QSpinBox()
        self.n_spin.setRange(10, 1000000)
        self.n_spin.setSingleStep(100)
        self.n_spin.setValue(1000)

        # max jogadas SPRT (spinbox)
        self.max_jog_spin = QSpinBox()
        self.max_jog_spin.setRange(10, 5000)
        self.max_jog_spin.setValue(200)

        # check auto preview
        self.auto_preview_chk = QCheckBox("Auto Preview (atualiza ao arrastar)")
        self.auto_preview_chk.setChecked(True)
        self.auto_preview_chk.stateChanged.connect(self._on_slider_changed)

        # botões
        btn_run = QPushButton("▶ Rodar Simulação (completa)")
        btn_run.clicked.connect(self.run_simulation_full)
        btn_preview = QPushButton("🔁 Forçar Preview (rápido)")
        btn_preview.clicked.connect(self._do_preview)
        btn_save = QPushButton("💾 Salvar CSV")
        btn_save.clicked.connect(self.save_csv)
        btn_explain = QPushButton("ℹ️ Explicações")
        btn_explain.clicked.connect(self.show_explanations)

        # organiza controles
        params_layout.addRow(self.alpha_label, self.alpha_slider)
        params_layout.addRow(self.beta_label, self.beta_slider)
        params_layout.addRow(self.p0_label, self.p0_slider)
        params_layout.addRow(self.p1_label, self.p1_slider)
        params_layout.addRow(self.fraud_label, self.fraud_slider)
        params_layout.addRow(QLabel("N jogadores (completo):"), self.n_spin)
        params_layout.addRow(QLabel("Max jogadas SPRT:"), self.max_jog_spin)
        params_layout.addRow(self.auto_preview_chk, None)
        params_layout.addRow(btn_run, btn_preview)
        params_layout.addRow(btn_save, btn_explain)

        params_box.setLayout(params_layout)
        left.addWidget(params_box)

        # explicações curtas/labels dinâmicos
        self.summary_label = QLabel("Preview desligado — mova os sliders ou ative Auto Preview.")
        self.summary_label.setWordWrap(True)
        left.addWidget(self.summary_label)
        left.addStretch()
        main.addLayout(left, 0)

        # painel direito: gráficos
        right = QVBoxLayout()
        self.fig, (self.ax1, self.ax2) = plt.subplots(1, 2, figsize=(9,4))
        self.canvas = FigureCanvas(self.fig)
        right.addWidget(self.canvas)
        main.addLayout(right, 1)

        # conectar sliders debounce (já conectados ao _on_slider_changed)
        # e fazer um preview inicial
        self._do_preview()

    # ---------- utilitários de mapeamento -----------
    def _alpha_value(self):
        return float(self.alpha_slider.value()) / 1000.0

    def _beta_value(self):
        return float(self.beta_slider.value()) / 1000.0

    def _p0_value(self):
        return float(self.p0_slider.value()) / 100.0

    def _p1_value(self):
        return float(self.p1_slider.value()) / 100.0

    def _fraud_value(self):
        return float(self.fraud_slider.value()) / 100.0

    # ---------- handlers ----------
    def _on_slider_changed(self, *_):
        # atualiza labels rapidamente
        self.alpha_label.setText(f"Alpha (FP max): {self._alpha_value():.3f}")
        self.beta_label.setText(f"Beta (FN max): {self._beta_value():.3f}")
        self.p0_label.setText(f"p0 (moeda justa): {self._p0_value():.2f}")
        self.p1_label.setText(f"p1 (trapaceiro): {self._p1_value():.2f}")
        self.fraud_label.setText(f"Taxa de trapaceiros: {int(self._fraud_value()*100)}%")

        # debounce preview - não rodar a cada micro-movimento
        if self.auto_preview_chk.isChecked():
            self._preview_timer.start(self.preview_debounce_ms)

    def _do_preview(self):
        # roda simulação reduzida para preview (rápido)
        try:
            alpha = self._alpha_value()
            beta = self._beta_value()
            p0 = self._p0_value()
            p1 = self._p1_value()
            fraud = self._fraud_value()
            res = simular_experimento(self.preview_players, fraud, p0, p1, alpha, beta, max_jogadas=self.max_jog_spin.value(), max_n_search=200)
        except Exception as e:
            self.summary_label.setText("Erro no preview: " + str(e))
            return

        # atualiza texto e gráficos
        sf = res['stats_fixo']; ss = res['stats_sprt']
        txt = []
        txt.append(f"[PREVIEW] {self.preview_players} jogadores (rápido):")
        txt.append(f"Teste fixo -> n = {res['n_opt']} (min. de jogadas), c = {res['c_opt']} (min. de caras para acusar)")
        txt.append(f"Teórico: FP (Falso Positivo )= {res['fp_theoretical']:.3f}  |  Poder (meta de trapaceiros capturados)= {res['power_theoretical']:.3f}")
        txt.append("")
        txt.append(f"Fixo (preview): TP = {sf['tp']}  FP = {sf['fp']}  Precisão = {sf['precisao']:.3f}  Acurácia = {sf['acuracia']:.3f}")
        txt.append(f"SPRT (preview): TP = {ss['tp']}  FP = {ss['fp']}  Precisão = {ss['precisao']:.3f}  Acurácia = {ss['acuracia']:.3f}  Jogadas méd = {ss['media_jogadas']:.1f}")
        txt.append("")
        txt.append("TP = verdadeiros positivos (trapaceiros capturados)")
        txt.append("FP = falsos positivos (jogadores justos acusados)")
        txt.append("Precisão = TP / (TP + FP)")
        txt.append("")
        txt.append("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
        txt.append(f"📊 FP real atingido (Fixo): {sf['taxa_fp']*100:.2f}% dos inocentes condenados (meta ≤ {alpha*100:.1f}%)")
        txt.append(f"📊 FP real atingido (SPRT): {ss['taxa_fp']*100:.2f}% dos inocentes condenados (meta ≤ {alpha*100:.1f}%)")
        txt.append(f"🎯 TP real atingido (Fixo): {sf['taxa_tp']*100:.2f}% dos trapaceiros capturados (meta ≥ {(1-beta)*100:.1f}%)")
        txt.append(f"🎯 TP real atingido (SPRT): {ss['taxa_tp']*100:.2f}% dos trapaceiros capturados (meta ≥ {(1-beta)*100:.1f}%)")
        txt.append("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
        txt.append("")
        txt.append("Regras definidas para essa análise:")
        txt.append("1. Condenar o minimo possível de jogadores justos (FP ≤ Alpha)")
        txt.append("2. Capturar o máximo possível de trapaceiros (Poder ≥ 1 - Beta)")
        txt.append("3. Entre soluções que atendam 1 e 2, escolher a que minimize n (teste fixo)")
        self.summary_label.setText("\n".join(txt))

        # plots
        self.ax1.clear(); self.ax2.clear()
        jogs = ss['jogadas_array']
        self.ax1.hist(jogs, bins=20)
        self.ax1.set_title("Distribuição de jogadas (SPRT) - preview")
        self.ax1.set_xlabel("Jogadas até decisão")
        self.ax1.set_ylabel("Frequência")

        labels = ['Fixo_FP','Fixo_TP','SPRT_FP','SPRT_TP']
        vals = [sf['taxa_fp'], sf['taxa_tp'], ss['taxa_fp'], ss['taxa_tp']]
        self.ax2.bar(range(len(labels)), vals)
        self.ax2.set_xticks(range(len(labels)))
        self.ax2.set_xticklabels(labels, rotation=45, ha='right')
        self.ax2.set_ylim(0, 1)
        self.ax2.set_title("Comparação FP / TP (preview)")

        self.fig.tight_layout()
        self.canvas.draw()

        # guarda último resultado (preview)
        self.last_result = res

    def run_simulation_full(self):
        # roda a simulação completa com N jogadores definido
        num_players = int(self.n_spin.value())
        alpha = self._alpha_value(); beta = self._beta_value()
        p0 = self._p0_value(); p1 = self._p1_value()
        fraud = self._fraud_value()
        max_jog = int(self.max_jog_spin.value())
        try:
            res = simular_experimento(num_players, fraud, p0, p1, alpha, beta, max_jogadas=max_jog, max_n_search=2000)
        except Exception as e:
            QMessageBox.critical(self, "Erro", str(e))
            return

        self.last_result = res
        sf = res['stats_fixo']; ss = res['stats_sprt']
        txt = []
        txt.append(f"[COMPLETO] {num_players} jogadores:")
        txt.append(f"Teste fixo -> n = {res['n_opt']} (min. de jogadas), c = {res['c_opt']} (min. de caras para acusar)")
        txt.append(f"Teórico: FP (Falso Positivo) = {res['fp_theoretical']:.4f}  |  Poder (meta de trapaceiros capturados) = {res['power_theoretical']:.4f}")
        txt.append("")
        txt.append("Fixo: TP = {tp}  FP = {fp}  Precisão = {prec:.3f}  Acurácia = {acc:.3f}".format(
            tp=sf['tp'], fp=sf['fp'], prec=sf['precisao'], acc=sf['acuracia']))
        txt.append("SPRT: TP = {tp}  FP = {fp}  Precisão = {prec:.3f}  Acurácia = {acc:.3f}  Jogadas méd = {mj:.1f}".format(
            tp=ss['tp'], fp=ss['fp'], prec=ss['precisao'], acc=ss['acuracia'], mj=ss['media_jogadas']))
        txt.append("")
        txt.append("TP = verdadeiros positivos (trapaceiros capturados)")
        txt.append("FP = falsos positivos (jogadores justos acusados)")
        txt.append("Precisão = TP / (TP + FP)")
        txt.append("")
        txt.append("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
        txt.append(f"📊 FP real atingido (Fixo): {sf['taxa_fp']*100:.2f}% dos inocentes condenados (meta ≤ {alpha*100:.1f}%)")
        txt.append(f"📊 FP real atingido (SPRT): {ss['taxa_fp']*100:.2f}% dos inocentes condenados (meta ≤ {alpha*100:.1f}%)")
        txt.append(f"🎯 TP real atingido (Fixo): {sf['taxa_tp']*100:.2f}% dos trapaceiros capturados (meta ≥ {(1-beta)*100:.1f}%)")
        txt.append(f"🎯 TP real atingido (SPRT): {ss['taxa_tp']*100:.2f}% dos trapaceiros capturados (meta ≥ {(1-beta)*100:.1f}%)")
        txt.append("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
        txt.append("")
        txt.append("Regras definidas para essa análise:")
        txt.append("1. Condenar o minimo possível de jogadores justos (FP ≤ Alpha)")
        txt.append("2. Capturar o máximo possível de trapaceiros (Poder ≥ 1 - Beta)")
        txt.append("3. Entre soluções que atendam 1 e 2, escolher a que minimize n (teste fixo)")
        self.summary_label.setText("\n".join(txt))

        # plots (full)
        self.ax1.clear(); self.ax2.clear()
        self.ax1.hist(ss['jogadas_array'], bins=30)
        self.ax1.set_title("Distribuição de jogadas (SPRT) - completa")
        self.ax1.set_xlabel("Jogadas até decisão")
        self.ax1.set_ylabel("Frequência")

        labels = ['Fixo_FP','Fixo_TP','SPRT_FP','SPRT_TP']
        vals = [sf['taxa_fp'], sf['taxa_tp'], ss['taxa_fp'], ss['taxa_tp']]
        self.ax2.bar(range(len(labels)), vals)
        self.ax2.set_xticks(range(len(labels)))
        self.ax2.set_xticklabels(labels, rotation=45, ha='right')
        self.ax2.set_ylim(0, 1)
        self.ax2.set_title("Comparação FP / TP (completa)")

        self.fig.tight_layout()
        self.canvas.draw()

    def save_csv(self):
        if not self.last_result:
            QMessageBox.information(self, "Nada para salvar", "Rode uma simulação (preview ou completa) primeiro.")
            return
        res = self.last_result
        fname, _ = QFileDialog.getSaveFileName(self, "Salvar CSV", f"cheat_results_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv", "CSV Files (*.csv)")
        if not fname:
            return
        with open(fname, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["player_id","is_cheater","accused_fixed","caras_fixed","accused_sprt","jogadas_sprt"])
            for i in range(len(res['is_cheater_array'])):
                accused_fixed, _, caras = res['resultados_fixo'][i]
                accused_sprt, jogs = res['resultados_sprt'][i]
                writer.writerow([i, int(res['is_cheater_array'][i]), int(accused_fixed), int(caras), int(accused_sprt), int(jogs)])
        QMessageBox.information(self, "Salvo", f"Resultados salvos em:\n{fname}")

    def show_explanations(self):
        dlg = ExplanationDialog(self)
        dlg.exec()

# ---------------------------
# Entrypoint
# ---------------------------

def main():
    app = QApplication(sys.argv)
    if qdarkstyle:
        try:
            app.setStyleSheet(qdarkstyle.load_stylesheet(qt_api='pyqt6'))
        except Exception:
            pass
    win = SPRTAnalyzerUI()
    win.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
