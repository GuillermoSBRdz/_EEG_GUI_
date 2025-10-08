from PySide6 import QtWidgets, QtCore
import pyqtgraph as pg
import numpy as np
import csv, time, os
from datetime import datetime
import serial, serial.tools.list_ports
from collections import deque
import threading
try:
    from scipy.signal import butter, lfilter, iirnotch, welch
    _SCIPY_OK = True
except Exception:
    _SCIPY_OK = False

class VentanaFFT(QtWidgets.QDialog):
    def __init__(self, padre, num_canales: int, get_ventana_fn, get_fs_fn, colores_canales):
        super().__init__(padre)
        self.setWindowTitle("FFT (Espectro) — estilo OpenBCI")
        self.resize(900, 500)

        self._get_ventana = get_ventana_fn
        self._get_fs = get_fs_fn
        self.num_canales = num_canales
        self.colores_canales = colores_canales

        layout = QtWidgets.QVBoxLayout(self)
        controles = QtWidgets.QHBoxLayout(); layout.addLayout(controles)

        controles.addWidget(QtWidgets.QLabel("Max Freq"))
        self.combo_fmax = QtWidgets.QComboBox(); self.combo_fmax.addItems(["30","40","60"]); self.combo_fmax.setCurrentText("60")
        controles.addWidget(self.combo_fmax)

        controles.addWidget(QtWidgets.QLabel("Y máx"))
        self.combo_ymax = QtWidgets.QComboBox(); self.combo_ymax.addItems(["Auto","50 µV","100 µV","200 µV"])
        self.combo_ymax.setCurrentText("100 µV")
        controles.addWidget(self.combo_ymax)

        self.check_log = QtWidgets.QCheckBox("Log"); self.check_log.setChecked(True)
        controles.addWidget(self.check_log)

        controles.addWidget(QtWidgets.QLabel("Smooth"))
        self.spin_smooth = QtWidgets.QDoubleSpinBox()
        self.spin_smooth.setRange(0.0, 0.99); self.spin_smooth.setSingleStep(0.05); self.spin_smooth.setValue(0.90)
        controles.addWidget(self.spin_smooth)

        controles.addStretch(1)
        self.label_fuente = QtWidgets.QLabel("Fuente: Filtrada")
        controles.addWidget(self.label_fuente)

        self.plot = pg.PlotWidget()
        self.plot.setLabel('bottom', 'Frecuencia', units='Hz')
        self.plot.setLabel('left', 'Amplitud', units='µV')
        self.plot.showGrid(x=True, y=True, alpha=0.2)
        layout.addWidget(self.plot, 1)

        self.curvas = []
        for i in range(self.num_canales):
            c = self.plot.plot([], [], pen=pg.mkPen(self.colores_canales[i], width=1.8), name=f"Ch {i+1}")
            self.curvas.append(c)

        self._prev_amp = [None]*self.num_canales
        self._f_plot = None

        self.timer = QtCore.QTimer(self); self.timer.setInterval(500)
        self.timer.timeout.connect(self._actualizar_fft); self.timer.start()

        self.combo_fmax.currentIndexChanged.connect(self._reconfigurar_ejes)
        self.combo_ymax.currentIndexChanged.connect(self._reconfigurar_ejes)
        self.check_log.toggled.connect(self._reconfigurar_ejes)
        self._reconfigurar_ejes()

    def closeEvent(self, e):
        try: self.timer.stop()
        except: pass
        return super().closeEvent(e)

    def _reconfigurar_ejes(self):
        try: fmax = float(self.combo_fmax.currentText())
        except: fmax = 60.0
        self.plot.setXRange(0, fmax, padding=0)

        modo_log = self.check_log.isChecked()
        self.plot.setLogMode(x=False, y=modo_log)

        ymax_txt = self.combo_ymax.currentText()
        if ymax_txt == "Auto":
            self.plot.enableAutoRange(axis=pg.ViewBox.YAxis, enable=True)
        else:
            self.plot.enableAutoRange(axis=pg.ViewBox.YAxis, enable=False)
            mapa = {"50 µV":50.0, "100 µV":100.0, "200 µV":200.0}
            ymax = mapa.get(ymax_txt, 100.0)
            self.plot.setYRange(0.1 if modo_log else 0.0, ymax, padding=0.05)

    def _actualizar_fft(self):
        fs = float(self._get_fs())
        if fs <= 0: return
        try: fmax = float(self.combo_fmax.currentText())
        except: fmax = 60.0
        alpha = float(self.spin_smooth.value())

        for ch in range(self.num_canales):
            y = self._get_ventana(ch, ventana_seg=2.0)
            if y is None or len(y) < 16:
                self.curvas[ch].setData([], [])
                self._prev_amp[ch] = None
                continue

            nper = min(len(y), 512)
            nover = int(nper * 0.5)
            f, pxx = welch(y, fs=fs, window="hann", nperseg=nper, noverlap=nover, detrend=False)

            # amplitud aproximada por bin: sqrt(PSD * Δf)
            df = float(f[1]-f[0]) if len(f) > 1 else 1.0
            amp = np.sqrt(np.maximum(pxx, 0.0) * df)

            m = (f >= 0.5) & (f <= fmax)
            f_use = f[m]; amp_use = amp[m]

            prev = self._prev_amp[ch]
            amp_suave = amp_use if prev is None or len(prev)!=len(amp_use) else (alpha*prev + (1.0-alpha)*amp_use)
            self._prev_amp[ch] = amp_suave

            self.curvas[ch].setData(f_use, amp_suave)


class DialogoADC(QtWidgets.QDialog):
    def __init__(self, padre=None, bits=24, vref=4.5, ganancia=24.0, bipolar=True):
        super().__init__(padre)
        self.setWindowTitle("Configuración ADC")
        layout = QtWidgets.QFormLayout(self)

        self.spin_bits = QtWidgets.QSpinBox()
        self.spin_bits.setRange(8, 32)
        self.spin_bits.setValue(bits)

        self.spin_vref = QtWidgets.QDoubleSpinBox()
        self.spin_vref.setRange(0.1, 10.0)
        self.spin_vref.setDecimals(4)
        self.spin_vref.setSingleStep(0.1)
        self.spin_vref.setValue(vref)

        self.spin_gan = QtWidgets.QDoubleSpinBox()
        self.spin_gan.setRange(0.1, 128.0)
        self.spin_gan.setDecimals(3)
        self.spin_gan.setSingleStep(0.5)
        self.spin_gan.setValue(ganancia)

        self.check_bip = QtWidgets.QCheckBox("Rango bipolar (±)")
        self.check_bip.setChecked(bipolar)

        layout.addRow("Bits (N):", self.spin_bits)
        layout.addRow("Vref (V):", self.spin_vref)
        layout.addRow("Ganancia (G):", self.spin_gan)
        layout.addRow(self.check_bip)

        botones = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel
        )
        botones.accepted.connect(self.accept)
        botones.rejected.connect(self.reject)
        layout.addRow(botones)

    def valores(self):
        return (
            int(self.spin_bits.value()),
            float(self.spin_vref.value()),
            float(self.spin_gan.value()),
            bool(self.check_bip.isChecked()),
        )

class HiloSerial(QtCore.QThread): #lee el puerto serial sin bloquear la GUI
    senal_muestra = QtCore.Signal(int, list)  
    senal_error = QtCore.Signal(str)

    def __init__(self, puerto, baudios, num_canales, padre=None):# datos como puerto, baudios y canales
        super().__init__(padre)
        self.puerto = puerto
        self.baudios = baudios
        self.num_canales = num_canales
        self._ejecutar = True
        self._serial = None

    def detener(self):# detiene el hilo y cierra el puerto
        self._ejecutar = False
        try:
            if self._serial and self._serial.is_open:
                self._serial.close()
        except:
            pass

    def run(self):  # método que se ejecuta al llamar .start(), es el bucle de lectrua 
        try:
            self._serial = serial.Serial(self.puerto, self.baudios, timeout=0.05)#abre el puerto
            buffer = b""
            while self._ejecutar:
                chunk = self._serial.read(self._serial.in_waiting or 1)
                if not chunk:
                    continue
                buffer += chunk
                while b'\n' in buffer:
                    linea, buffer = buffer.split(b'\n', 1)
                    try:
                        s = linea.decode('utf-8', errors='ignore').strip()
                    except:
                        continue
                    partes = s.split(',')#convierte la linea a texto y lo divide por comas
                    if len(partes) == 2 + self.num_canales and partes[0] == "EEG":
                        try:
                            tiempo_ms = int(partes[1])
                            canales = [float(v) for v in partes[2:]]
                            self.senal_muestra.emit(tiempo_ms, canales)
                        except:
                            pass
        except Exception as e:
            self.senal_error.emit(str(e))

class VentanaPrincipal(QtWidgets.QMainWindow):
    def __init__(self, canales: int = 8):
        super().__init__()
        self.setWindowTitle("EEG GUI")
        self.resize(1100, 700)

        self.num_canales = canales

        # Paleta de colores compartida (un color por canal)
        self.colores_canales = [
            pg.intColor(i, hues=self.num_canales, values=1, maxValue=255)
            for i in range(self.num_canales)
        ]
        
        widget_central = QtWidgets.QWidget()
        self.setCentralWidget(widget_central)
        layout_vertical = QtWidgets.QVBoxLayout(widget_central)

        layout_controles = QtWidgets.QHBoxLayout()
        layout_vertical.addLayout(layout_controles)

        layout_controles.addWidget(QtWidgets.QLabel("Fuente:")) #fuente de datos
        self.combo_fuente = QtWidgets.QComboBox()
        self.combo_fuente.addItems(["Serial", "Simulación", "archivo"])
        layout_controles.addWidget(self.combo_fuente)

        layout_controles.addWidget(QtWidgets.QLabel("Puerto:")) #seleccion del puerto serial 
        self.combo_puerto = QtWidgets.QComboBox()
        layout_controles.addWidget(self.combo_puerto)
        self.boton_refrescar = QtWidgets.QPushButton("↻")
        layout_controles.addWidget(self.boton_refrescar)

        layout_controles.addWidget(QtWidgets.QLabel("Baudios:"))# selecciona la cantidad de baudips
        self.spin_baudios = QtWidgets.QSpinBox()
        self.spin_baudios.setRange(9600, 1000000)
        self.spin_baudios.setValue(115200)
        self.spin_baudios.setSingleStep(9600)
        layout_controles.addWidget(self.spin_baudios)

        self.check_convertir_uV = QtWidgets.QCheckBox("Convertir a µV")
        self.check_convertir_uV.setChecked(True)
        layout_controles.addWidget(self.check_convertir_uV)

        self.boton_config_adc = QtWidgets.QPushButton("Config ADC…")
        layout_controles.addWidget(self.boton_config_adc)

        self.boton_abrir = QtWidgets.QPushButton("Abrir Archivo")
        layout_controles.addWidget(self.boton_abrir)

        self.check_hpf = QtWidgets.QCheckBox("HPF"); self.check_hpf.setChecked(True)#checks de filtros
        self.check_lpf = QtWidgets.QCheckBox("LPF"); self.check_lpf.setChecked(True)
        self.check_notch = QtWidgets.QCheckBox("Notch"); self.check_notch.setChecked(True)
        layout_controles.addWidget(self.check_hpf)
        layout_controles.addWidget(self.check_lpf)
        layout_controles.addWidget(self.check_notch)

        layout_controles.addWidget(QtWidgets.QLabel("Notch:"))#seleccion de notch
        self.combo_notch = QtWidgets.QComboBox()
        self.combo_notch.addItems(["50", "60"])
        layout_controles.addWidget(self.combo_notch)

        self.boton_iniciar = QtWidgets.QPushButton("Iniciar")#botones de iniciar y detener 
        self.boton_detener = QtWidgets.QPushButton("Detener"); self.boton_detener.setEnabled(False)
        self.boton_grabar = QtWidgets.QPushButton("Grabar"); self.boton_grabar.setEnabled(False)  # solo habilitado cuando hay adquisición corriendo
        layout_controles.addWidget(self.boton_iniciar)
        layout_controles.addWidget(self.boton_detener)
        layout_controles.addWidget(self.boton_grabar)
        layout_controles.addStretch(1)

        self.boton_fft = QtWidgets.QPushButton("FFT…")#boton fft
        layout_controles.addWidget(self.boton_fft)

        self.area_graficos = pg.GraphicsLayoutWidget()#area de graficos
        layout_vertical.addWidget(self.area_graficos, 1)

        # --- Tabla de potencia en bandas y rms---
        self.tabla_bandas = QtWidgets.QTableWidget(self.num_canales, 7)
        self.tabla_bandas.setHorizontalHeaderLabels([
            "µV RMS", "Δ (0.5–4)", "θ (4–8)", "α (8–12)", "β (12–30)", "γ (30–40)", "f_pico (Hz)"
        ])
        self.tabla_bandas.verticalHeader().setVisible(True)
        for i in range(self.num_canales):
            self.tabla_bandas.setVerticalHeaderItem(i, QtWidgets.QTableWidgetItem(f"Canal {i+1}"))
        self.tabla_bandas.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        layout_vertical.addWidget(self.tabla_bandas)

        self.lista_plots = []
        self.lista_curvas = []
        self._crear_graficas_canales()

        self.barra_estado = self.statusBar()#barra de estado
        self.barra_estado.showMessage("Interfaz lista")

        # buffers
        self.frecuencia = 200
        self.max_muestras = 1000
        self.buffers_canales = [list(np.zeros(self.max_muestras)) for _ in range(self.num_canales)]
        self.buffer_tiempo = list(np.zeros(self.max_muestras, dtype=int))
        self.indice = 0
        #timer
        self.timer_graficar = QtCore.QTimer(self)
        self.timer_graficar.setInterval(50)
        self.timer_graficar.timeout.connect(self._actualizar_graficas)
        # --- Timer de bandas (PSD/Welch) ---
        self.timer_bandas = QtCore.QTimer(self)
        self.timer_bandas.setInterval(500)  # cada 0.5 s
        self.timer_bandas.timeout.connect(self._actualizar_bandas)

        # csv
        self.archivo_csv = None
        self.escritor_csv = None

        # workers
        self.hilo_serial = None
        self.timer_simulacion = None
        self.t0 = None
        #grabacion
        self.grabando = False
        self.cola_escritura = deque()   # filas pendientes de escribir
        self.hilo_escritura = None

        # --- Parámetros ADC / Conversión (por defecto ADS1299) ---
        self.adc_bits = 24          # N bits
        self.adc_vref = 4.5         # Voltios
        self.adc_ganancia = 24.0    # Ganancia
        self.adc_bipolar = True     # rango ± (usa 2^(N-1))
        self.factor_uV_por_cuenta = None
        self._recalcular_factor_conversion()

        # --- Parámetros de filtros (estándar EEG) ---
        self.fc_pasa_alto = 0.5     # Hz
        self.fc_pasa_bajo = 40.0    # Hz
        self.orden_banda  = 4
        self.Q_notch      = 35.0    # calidad del notch

        # Coeficientes y estados (por canal)
        self.b_banda = self.a_banda = None
        self.b_notch = self.a_notch = None
        self.estado_banda = [None] * self.num_canales  # estados zi por canal
        self.estado_notch = [None] * self.num_canales

        # señales
        self.combo_fuente.currentIndexChanged.connect(self._cambio_fuente)
        self.boton_abrir.clicked.connect(self._abrir_csv)
        self.boton_iniciar.clicked.connect(self._iniciar)
        self.boton_detener.clicked.connect(self._detener)
        self.boton_refrescar.clicked.connect(self._listar_puertos)
        self.boton_grabar.clicked.connect(self._grabar_toggle)
        self.boton_config_adc.clicked.connect(self._abrir_config_adc)
        self.check_convertir_uV.toggled.connect(self._recalcular_factor_conversion)
        self.check_hpf.toggled.connect(self._redisenar_filtros)
        self.check_lpf.toggled.connect(self._redisenar_filtros)
        self.check_notch.toggled.connect(self._redisenar_filtros)
        self.combo_notch.currentIndexChanged.connect(self._redisenar_filtros)
        self.boton_fft.clicked.connect(self._abrir_fft)#señal boton fft
        self._listar_puertos()

    def _arrancar_replay_csv(self):
        # Parar cualquier fuente anterior (serial/simulación/grabación)
        self._detener_fuente_actual()

        # Verificación mínima
        if not hasattr(self, "_csv_muestras") or not self._csv_muestras:
            return

        # Reset buffers y timers de UI
        self.indice = 0
        self.timer_graficar.start()
        self.timer_bandas.start()

        # Crea/reinicia timer de replay
        # Usamos el paso temporal del archivo (si hay tiempo_ms irregular, igual usamos un periodo medio por fs).
        periodo_ms = int(round(1000.0 / max(1.0, float(self.frecuencia))))
        if hasattr(self, "_timer_replay") and self._timer_replay is not None:
            try: self._timer_replay.stop()
            except: pass
        self._timer_replay = QtCore.QTimer(self)
        self._timer_replay.setInterval(max(1, periodo_ms))
        self._timer_replay.timeout.connect(self._tick_replay_csv)
        self._timer_replay.start()

    def _tick_replay_csv(self):
        if self._csv_idx >= len(self._csv_muestras):
            # Llegamos al final del archivo
            try: self._timer_replay.stop()
            except: pass
            self.barra_estado.showMessage("Reproducción CSV finalizada")
            return

        t_ms = int(self._csv_tiempos_ms[self._csv_idx])
        valores = [float(v) for v in self._csv_muestras[self._csv_idx]]

        # En CSV ya están en µV normalmente → NO aplicar factor de conversión aquí.
        # Pero sí aplicamos filtros para que la GUI sea consistente:
        valores = self._filtrar_muestra(valores)

        # Insertar en buffers (esto actualiza trazas y alimenta RMS/bandas/FFT)
        self._insertar_muestra(t_ms, valores)

        self._csv_idx += 1


    def _abrir_csv(self):
        ruta, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Abrir CSV", "", "CSV (*.csv)"
        )
        if not ruta:
            return

        # --- Parsear CSV (comentarios, encabezado y datos)
        fs_csv = None
        unidades = None
        headers = None
        datos = []
        try:
            with open(ruta, "r", encoding="utf-8") as f:
                r = csv.reader(f)
                for row in r:
                    if not row:
                        continue
                    # Comentarios tipo "# fs=200Hz", "# unidades=uV"
                    if row[0].startswith("#"):
                        linea = ",".join(row)
                        if "fs=" in linea:
                            try:
                                # soporta "# fs=200Hz" o "# fs=200"
                                t = linea.split("fs=")[1]
                                t = t.split("Hz")[0]
                                fs_csv = float(t.strip())
                            except:
                                pass
                        if "unidades=" in linea:
                            unidades = linea.split("unidades=")[1].strip()
                        continue

                    # Encabezado de datos (opcional)
                    if headers is None and ("tiempo_ms" in row[0] or row[0].lower() == "tiempo_ms"):
                        headers = [x.strip() for x in row]
                        continue

                    # Fila de datos
                    try:
                        valores = [float(x) for x in row]
                    except:
                        continue
                    datos.append(valores)
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "CSV", f"No se pudo leer el archivo:\n{e}")
            return

        if not datos:
            QtWidgets.QMessageBox.warning(self, "CSV", "No se encontraron datos.")
            return

        # --- Determinar columnas (tiempo + canales) o (solo canales)
        # Caso A: con encabezado "tiempo_ms, canal1, canal2, ..."
        tiene_tiempo = False
        if headers is not None:
            tiene_tiempo = headers[0].lower() == "tiempo_ms"
            ncols = len(headers)
        else:
            ncols = len(datos[0])

        # Inferir cantidad de canales y tiempo
        if tiene_tiempo:
            nch = ncols - 1
            # Revisar consistencia
            if nch <= 0:
                QtWidgets.QMessageBox.warning(self, "CSV", "No se detectaron canales.")
                return
            tiempos_ms = [int(row[0]) for row in datos]
            muestras = [row[1:] for row in datos]
            # Si no se pudo leer fs en metadatos, estimarlo con la primera diferencia
            if fs_csv is None and len(tiempos_ms) > 1:
                dt_ms = max(1, tiempos_ms[1] - tiempos_ms[0])
                fs_csv = 1000.0 / dt_ms
        else:
            # Caso B: sin tiempo explícito -> o bien [tiempo + canales] sin encabezado, o solo canales.
            # Heurística: si ncols == num_canales + 1, considerar col0 tiempo; si no, suponer SOLO canales.
            if ncols == self.num_canales + 1:
                tiene_tiempo = True
                tiempos_ms = [int(row[0]) for row in datos]
                muestras = [row[1:] for row in datos]
                if fs_csv is None and len(tiempos_ms) > 1:
                    dt_ms = max(1, tiempos_ms[1] - tiempos_ms[0])
                    fs_csv = 1000.0 / dt_ms
            else:
                # Solo canales: necesitamos fs de metadatos
                if fs_csv is None:
                    QtWidgets.QMessageBox.warning(
                        self, "CSV",
                        "El CSV no trae tiempo y no se pudo inferir fs de comentarios. Añade '# fs=200Hz' al inicio."
                    )
                    return
                muestras = datos
                # Construir tiempo sintético
                dt_ms = int(round(1000.0 / fs_csv))
                tiempos_ms = [i * dt_ms for i in range(len(muestras))]
                nch = ncols

        # --- Adaptar GUI si # de canales del CSV != actual
        if nch != self.num_canales:
            self._set_num_canales(nch)

        # --- Guardar dataset para replay
        self._csv_ruta = ruta
        self._csv_tiempos_ms = tiempos_ms
        self._csv_muestras = muestras
        self._csv_idx = 0
        if fs_csv is not None and fs_csv > 0:
            self.frecuencia = float(fs_csv)
        self.barra_estado.showMessage(f"CSV cargado: {os.path.basename(ruta)} | fs={self.frecuencia:.1f} Hz | canales={self.num_canales}")

        # --- Arrancar reproducción offline
        self._arrancar_replay_csv()


    def _set_num_canales(self, n):
        #"""Reconfigura UI y estados si cambia la cantidad de canales."""
        if n == self.num_canales:
            return
        self.num_canales = n

        # Colores y trazas (tiempo)
        self.colores_canales = [pg.intColor(i, hues=self.num_canales, values=1, maxValue=255)
                                for i in range(self.num_canales)]
        self._crear_graficas_canales()

        # Tabla (rms y bandas)
        self.tabla_bandas.setRowCount(self.num_canales)
        for i in range(self.num_canales):
            self.tabla_bandas.setVerticalHeaderItem(i, QtWidgets.QTableWidgetItem(f"Canal {i+1}"))

        # Buffers circulares
        self.buffers_canales = [list(np.zeros(self.max_muestras)) for _ in range(self.num_canales)]
        self.buffer_tiempo = list(np.zeros(self.max_muestras, dtype=int))
        self.indice = 0

        # Estados de filtros
        self.estado_banda = [None] * self.num_canales
        self.estado_notch = [None] * self.num_canales

        # Rediseñar filtros con nueva configuración
        self._redisenar_filtros()


    def _abrir_fft(self):
        get_ventana = lambda ch, ventana_seg=2.0: self._extraer_ventana(ch, ventana_seg=ventana_seg)
        get_fs = lambda: self.frecuencia
        if not hasattr(self, "_ventana_fft") or self._ventana_fft is None or not self._ventana_fft.isVisible():
            self._ventana_fft = VentanaFFT(self, self.num_canales, get_ventana, get_fs, self.colores_canales)
            self._ventana_fft.show()
        else:
            self._ventana_fft.raise_()
            self._ventana_fft.activateWindow()


    def _extraer_ventana(self, canal_idx: int, ventana_seg: float = 2.0):
       # """Devuelve un vector numpy con la última ventana de 'ventana_seg' del canal indicado."""
        n_win = int(self.frecuencia * ventana_seg)
        n = min(self.indice, self.max_muestras, n_win)
        if n <= 4:
            return None
        start = (self.indice - n) % self.max_muestras
        buf = self.buffers_canales[canal_idx]
        if start + n <= self.max_muestras:
            y = np.array(buf[start:start+n], dtype=float)
        else:
            y = np.array(buf[start:] + buf[: (start+n) % self.max_muestras], dtype=float)
        # quitar media para estabilidad del PSD
        y = y - np.mean(y)
        return y

    def _potencia_bandas(self, y: np.ndarray, fs: float):
        #"""Calcula µV RMS y potencia por bandas con Welch. Devuelve dict."""
        if not _SCIPY_OK or y is None or len(y) < 8:
            return None

        # µV RMS en el dominio del tiempo
        rms = float(np.sqrt(np.mean(y*y)))

        # Welch (PSD en µV^2/Hz)
        nper = min(len(y), 512)
        nover = int(nper * 0.5)
        if nper < 16:
            return None
        f, pxx = welch(y, fs=fs, window="hann", nperseg=nper, noverlap=nover, detrend=False)

        def band_power(f1, f2):
            m = (f >= f1) & (f < f2)
            if not np.any(m):
                return 0.0
            # integrar densidad espectral (µV^2/Hz) sobre Hz -> µV^2
            return float(np.trapz(pxx[m], f[m]))

        # Bandas clásicas (limitadas a 40 Hz por tu LPF)
        p_delta = band_power(0.5, 4.0)
        p_theta = band_power(4.0, 8.0)
        p_alpha = band_power(8.0, 12.0)
        p_beta  = band_power(12.0, 30.0)
        p_gamma = band_power(30.0, 40.0)

        # Frecuencia pico dentro de banda pasante típica
        mask_pb = (f >= 0.5) & (f <= 40.0)
        f_pico = float(f[mask_pb][np.argmax(pxx[mask_pb])]) if np.any(mask_pb) else 0.0

        return {
            "rms": rms,
            "delta": p_delta, "theta": p_theta, "alpha": p_alpha,
            "beta": p_beta, "gamma": p_gamma, "f_pico": f_pico
        }

    def _actualizar_bandas(self):
        #"""Refresca la tabla de µV RMS y potencias por bandas para todos los canales."""
        if not _SCIPY_OK:
            return
        fs = float(self.frecuencia)
        for i in range(self.num_canales):
            y = self._extraer_ventana(i, ventana_seg=2.0)  # ~2 s
            res = self._potencia_bandas(y, fs)
            if res is None:
                for c in range(7):  # limpiar las 7 columnas
                    self.tabla_bandas.setItem(i, c, QtWidgets.QTableWidgetItem(""))
                continue
            # Formato: µV RMS con 1 decimal, potencias en µV^2 (1 decimal), f_pico con 2 dec
            vals = [
                f"{res['rms']:.1f}",   # µV RMS
                f"{res['delta']:.1f}",
                f"{res['theta']:.1f}",
                f"{res['alpha']:.1f}",
                f"{res['beta']:.1f}",
                f"{res['gamma']:.1f}",
                f"{res['f_pico']:.2f}",
            ]
            for c, txt in enumerate(vals):
                self.tabla_bandas.setItem(i, c, QtWidgets.QTableWidgetItem(txt))



    def _redisenar_filtros(self):
    #"""Calcula coeficientes y reinicia estados de filtros según toggles actuales."""
        if not _SCIPY_OK:
            self.barra_estado.showMessage("SciPy no disponible: filtros desactivados")
            self.b_banda = self.a_banda = None
            self.b_notch = self.a_notch = None
            self.estado_banda = [None]*self.num_canales
            self.estado_notch = [None]*self.num_canales
            return

        fs = float(self.frecuencia)
        nyq = 0.5 * fs

        # Pasa-banda si HPF o LPF están activos (combinado 0.5–40 Hz)
        usar_banda = self.check_hpf.isChecked() or self.check_lpf.isChecked()
        if usar_banda:
            low = max(self.fc_pasa_alto / nyq, 1e-6)
            high = min(self.fc_pasa_bajo / nyq, 0.999999)
            if low >= high:
                self.b_banda = self.a_banda = None
                self.estado_banda = [None]*self.num_canales
            else:
                self.b_banda, self.a_banda = butter(self.orden_banda, [low, high], btype='band')
                import numpy as _np
                nzi = max(len(self.a_banda), len(self.b_banda)) - 1
                self.estado_banda = [ _np.zeros(nzi) for _ in range(self.num_canales) ]
        else:
            self.b_banda = self.a_banda = None
            self.estado_banda = [None]*self.num_canales

        # Notch 50/60
        if self.check_notch.isChecked():
            f0 = 50.0 if self.combo_notch.currentText() == "50" else 60.0
            w0 = f0 / nyq
            w0 = min(max(w0, 1e-6), 0.999999)
            self.b_notch, self.a_notch = iirnotch(w0, self.Q_notch)
            import numpy as _np
            nzi = max(len(self.a_notch), len(self.b_notch)) - 1
            self.estado_notch = [ _np.zeros(nzi) for _ in range(self.num_canales) ]
        else:
            self.b_notch = self.a_notch = None
            self.estado_notch = [None]*self.num_canales

    def _filtrar_muestra(self, valores_por_canal):
        #"""Aplica pasa-banda y/o notch por canal, preservando estados (estilo tiempo real)."""
        if not _SCIPY_OK:
            return valores_por_canal

        y = valores_por_canal

        # Pasa-banda
        if self.b_banda is not None and self.a_banda is not None:
            yy = []
            for i, x in enumerate(y):
                xi = [float(x)]
                zi = self.estado_banda[i]
                if zi is None:
                    import numpy as _np
                    zi = _np.zeros(max(len(self.a_banda), len(self.b_banda)) - 1)
                    self.estado_banda[i] = zi
                out, zf = lfilter(self.b_banda, self.a_banda, xi, zi=zi)
                self.estado_banda[i] = zf
                yy.append(float(out[0]))
            y = yy

        # Notch
        if self.b_notch is not None and self.a_notch is not None:
            yy = []
            for i, x in enumerate(y):
                xi = [float(x)]
                zi = self.estado_notch[i]
                if zi is None:
                    import numpy as _np
                    zi = _np.zeros(max(len(self.a_notch), len(self.b_notch)) - 1)
                    self.estado_notch[i] = zi
                out, zf = lfilter(self.b_notch, self.a_notch, xi, zi=zi)
                self.estado_notch[i] = zf
                yy.append(float(out[0]))
            y = yy

        return y

    def _recalcular_factor_conversion(self):
        #Calcula µV por cuenta según N bits, Vref, ganancia y bipolaridad.
        if not self.check_convertir_uV.isChecked():
            self.factor_uV_por_cuenta = None
            return
        denom = 2 ** (self.adc_bits - 1) if self.adc_bipolar else (2 ** self.adc_bits - 1)
        try:
            self.factor_uV_por_cuenta = (self.adc_vref / (self.adc_ganancia * denom)) * 1e6  # µV/cuenta
        except Exception:
            self.factor_uV_por_cuenta = None

    def _abrir_config_adc(self):
        dlg = DialogoADC(self, bits=self.adc_bits, vref=self.adc_vref,
                         ganancia=self.adc_ganancia, bipolar=self.adc_bipolar)
        if dlg.exec() == QtWidgets.QDialog.Accepted:
            self.adc_bits, self.adc_vref, self.adc_ganancia, self.adc_bipolar = dlg.valores()
            self._recalcular_factor_conversion()
            if self.factor_uV_por_cuenta is not None:
                self.barra_estado.showMessage(
                    f"ADC: {self.adc_bits} bits, Vref={self.adc_vref} V, G={self.adc_ganancia}, "
                    f"{'±' if self.adc_bipolar else '0..Vref'} | factor={self.factor_uV_por_cuenta:.6f} µV/cuenta"
                )
            else:
                self.barra_estado.showMessage("Conversión a µV desactivada")

    def _crear_graficas_canales(self):
        self.area_graficos.clear()
        self.lista_plots.clear()
        self.lista_curvas.clear()

        placeholder = np.zeros(500, dtype=float)
        for i in range(self.num_canales):
            p = self.area_graficos.addPlot(row=i, col=0)
            p.setMenuEnabled(False)
            p.setMouseEnabled(x=False, y=False)
            p.setYRange(-100, 100)
            p.hideAxis("left"); p.hideAxis("bottom")
            curva = p.plot(placeholder, pen=pg.mkPen(self.colores_canales[i], width=1.8))
            p.showGrid(x=True, y=True, alpha=0.15)  # ayuda visual
            color_hex = self.colores_canales[i].name()  # '#RRGGBB'
            texto = pg.TextItem(html=f"<span style='color:{color_hex};'>Canal {i+1}</span>", anchor=(0,1))
            p.addItem(texto)
            texto.setPos(0, 90)
            self.lista_plots.append(p)
            self.lista_curvas.append(curva)

    def _cambio_fuente(self, idx: int):# Mensaje informativo al cambiar “Fuente”
        modo = self.combo_fuente.currentText()
        self.barra_estado.showMessage(f"Modo seleccionado: {modo}")

    def _abrir_edf(self):
        self.barra_estado.showMessage("Abrir Archivo (aun no disponible)")
        QtWidgets.QMessageBox.information(self, "Abrir Archivo", "Esta acción estará disponible más adelante.")

    def _listar_puertos(self):#lista de puerto detectados
        self.combo_puerto.clear()
        try:
            puertos = serial.tools.list_ports.comports()
            for p in puertos:
                self.combo_puerto.addItem(p.device)
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, "Puertos", f"No se pudieron listar: {e}")


    def _insertar_muestra(self, tiempo_ms: int, canales: list[int]):
        pos = self.indice % self.max_muestras
        self.buffer_tiempo[pos] = tiempo_ms
        for i in range(self.num_canales):
            valor = float(canales[i]) if i < len(canales) else 0
            self.buffers_canales[i][pos] = valor
        self.indice += 1

    def _actualizar_graficas(self):
        n = min(self.indice, self.max_muestras)
        if n <= 1:
            return
        inicio = (self.indice - n) % self.max_muestras
        if inicio + n <= self.max_muestras:
            for i, curva in enumerate(self.lista_curvas):
                y = self.buffers_canales[i][inicio:inicio+n]
                curva.setData(y)
        else:
            for i, curva in enumerate(self.lista_curvas):
                y = self.buffers_canales[i][inicio:] + self.buffers_canales[i][: (inicio+n) % self.max_muestras]
                curva.setData(y)

    def _iniciar_simulacion(self):
        self._detener_fuente_actual()
        self.timer_graficar.start()
        self.timer_simulacion = QtCore.QTimer(self)
        self.t0 = time.perf_counter()
        self.timer_simulacion.setInterval(5)
        self.timer_simulacion.timeout.connect(self._tic_simulacion)
        self.timer_simulacion.start()
        self.boton_grabar.setEnabled(True)
        self.barra_estado.showMessage("Simulación iniciada (~200 Hz)")
        self._redisenar_filtros()
        self.timer_bandas.start() 

    def _tic_simulacion(self):
        tiempo_ms = int((time.perf_counter() - self.t0) * 1000)
        valores = []
        t = tiempo_ms / 1000.0
        for i in range(self.num_canales):
            # bandas EEG variadas
            f = [2.0, 5.0, 10.0, 20.0, 8.0, 12.0, 6.0, 15.0][i % 8]
            s = np.sin(2 * np.pi * f * t)
            valores.append(50.0 * s + np.random.uniform(-5.0, 5.0))  # µV (float)

        # FILTROS
        valores_filtrados = self._filtrar_muestra(valores)

        # Buffers + cola
        self._insertar_muestra(tiempo_ms, valores_filtrados)
        if self.grabando:
            self.cola_escritura.append([tiempo_ms] + valores_filtrados)

    def _iniciar_serial(self):
        self._detener_fuente_actual()
        puerto = self.combo_puerto.currentText().strip()
        baudios = self.spin_baudios.value()
        if not puerto:
            QtWidgets.QMessageBox.warning(self, "Serial", "Selecciona un puerto.")
            self.boton_iniciar.setEnabled(True)
            self.boton_detener.setEnabled(False)
            return
        self.timer_graficar.start()#refresca la grafica 
        self.hilo_serial = HiloSerial(puerto, baudios, self.num_canales)
        self.hilo_serial.senal_muestra.connect(self._on_muestra_serial)
        self.hilo_serial.senal_error.connect(self._on_error_serial)
        self.hilo_serial.start()#ejecuta run en otro hilo
        self.boton_grabar.setEnabled(True)
        self.barra_estado.showMessage(f"Serial {puerto} @ {baudios} abierto.")
        self._redisenar_filtros()
        self.timer_bandas.start() 

    @QtCore.Slot(int, list)  # recibe muestras del hilo serial y las integra a buffers
    def _on_muestra_serial(self, tiempo_ms, canales):
        # 1) asegurar float
        vals = [float(x) for x in canales]
        # 2) aplicar conversión a µV si está activada (si Arduino manda crudo)
        if self.factor_uV_por_cuenta is not None:
            vals = [v * self.factor_uV_por_cuenta for v in vals]
            
        # FILTROS
        vals = self._filtrar_muestra(vals)
        # 3) guardar en buffers y en cola si grabando
        self._insertar_muestra(tiempo_ms, vals)
        if self.grabando:
            self.cola_escritura.append([tiempo_ms] + vals)
    
    @QtCore.Slot(str)#muestra error del hilo serial y detiene fuentes
    def _on_error_serial(self, msg):
        QtWidgets.QMessageBox.critical(self, "Serial", msg)
        self._detener()

    def _finalizar_grabacion(self):
        #"""Cierra con seguridad una grabación en curso y deja lista la UI para una nueva."""
        if not self.grabando:
            return
        self.grabando = False

        # Vaciar cola pendiente
        try:
            while self.cola_escritura:
                bloque = []
                while self.cola_escritura and len(bloque) < 1000:
                    bloque.append(self.cola_escritura.popleft())
                if bloque:
                    self.escritor_csv.writerows(bloque)
                    self.archivo_csv.flush()
        except Exception as e:
            print("Error vaciando cola")

        # Esperar hilo escritor
        try:
            if self.hilo_escritor:
                while self.hilo_escritor.is_alive():
                    QtCore.QThread.msleep(50)
        except Exception as e:
            print("Error esperando hilo escritor")
        self.hilo_escritor = None

        # Cerrar archivo
        try:
            if self.archivo_csv:
                try:
                    self.archivo_csv.flush()
                    os.fsync(self.archivo_csv.fileno())
                except Exception as e:
                    print("Error en flush/fsync",e)
                try:
                    self.archivo_csv.close()
                except Exception as e:
                    print("Error al cerrar archivo",e)
        except Exception as e:
            print("Error manejando archivo", e)

        self.archivo_csv = None
        self.escritor_csv = None
        self.ruta_csv = None

        # UI lista para nueva grabación
        self.boton_grabar.setText("Grabar")
        self.boton_grabar.setEnabled(True)
        self.barra_estado.showMessage("Grabación detenida")

    def _grabar_toggle(self):
        # 1) Si ya estoy grabando, detener.
        if self.grabando:
            self._finalizar_grabacion()
            return

        # 2) Si NO estoy grabando, iniciar.
        ruta, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Guardar EEG",
            f"captura_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            "CSV (*.csv)"
        )
        if not ruta:
            return

        # Abrir CSV y escribir cabecera
        try:
            self.archivo_csv = open(ruta, 'w', newline='', encoding='utf-8')
            self.escritor_csv = csv.writer(self.archivo_csv)
            self.ruta_csv = ruta

            # Metadatos (comentarios)
            self.escritor_csv.writerow([f"# fs={self.frecuencia}Hz"])
            unidades = "uV" if self.check_convertir_uV.isChecked() else "(crudo)"
            self.escritor_csv.writerow([f"# unidades={unidades}"])
            self.escritor_csv.writerow([
                f"# adc_bits={self.adc_bits}",
                f"adc_vref={self.adc_vref}V",
                f"adc_ganancia={self.adc_ganancia}",
                f"adc_bipolar={'si' if self.adc_bipolar else 'no'}",
                f"factor_uV_por_cuenta={self.factor_uV_por_cuenta if self.factor_uV_por_cuenta else 'N/A'}",
            ])
            # Encabezado de datos
            self.escritor_csv.writerow(['tiempo_ms'] + [f'canal{i+1}' for i in range(self.num_canales)])
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "CSV", f"No se pudo abrir archivo:\n{e}")
            self.archivo_csv = None
            self.escritor_csv = None
            self.ruta_csv = None
            return

        # (Opcional) Pre-roll: vuelca últimos N segundos si existen
        ventana_preroll_s = 5.0
        n_preroll = int(self.frecuencia * ventana_preroll_s)
        n = min(self.indice, self.max_muestras, n_preroll)
        if n > 0:
            inicio = (self.indice - n) % self.max_muestras
            for j in range(n):
                pos = (inicio + j) % self.max_muestras
                fila = [self.buffer_tiempo[pos]] + [self.buffers_canales[i][pos] for i in range(self.num_canales)]
                self.escritor_csv.writerow(fila)
            try:
                self.archivo_csv.flush()
                os.fsync(self.archivo_csv.fileno())
            except:
                pass

        # Activar modo grabación
        self.grabando = True
        self.boton_grabar.setText("Detener grabación")

        # Lanzar hilo escritor (si no existe)
        self.hilo_escritura = threading.Thread(target=self._escritura_loop, daemon=True)
        self.hilo_escritura.start()

        self.barra_estado.showMessage(f"Grabando en: {ruta}")



    def _escritura_loop(self):
        while self.grabando or self.cola_escritura:
            bloque = []
            while self.cola_escritura and len(bloque) < 500:
                bloque.append(self.cola_escritura.popleft())
            if bloque and self.escritor_csv:
                try:
                    self.escritor_csv.writerows(bloque)
                    self.archivo_csv.flush()
                except: pass
            QtCore.QThread.msleep(50)

    def _detener_fuente_actual(self):#detiene cualquie fuente activa y ciera csv
        self._finalizar_grabacion()
        if self.timer_simulacion is not None:
            try: self.timer_simulacion.stop()
            except: pass
            self.timer_simulacion = None
        if self.hilo_serial:
            try:
                self.hilo_serial.detener()
                self.hilo_serial.wait(500)
            except:
                pass
            self.hilo_serial = None
        self.timer_graficar.stop()
        self.timer_bandas.stop()
        

    def _iniciar(self):#inicia la fuente selecciona 
        modo = self.combo_fuente.currentText()
        self.boton_iniciar.setEnabled(False)
        self.boton_detener.setEnabled(True)
        if modo == "Serial":
            self._iniciar_serial()
        elif modo == "Simulación":
            self._iniciar_simulacion()
        else:
            self.barra_estado.showMessage("aún no disponible")
            self.boton_iniciar.setEnabled(True)
            self.boton_detener.setEnabled(False)

    def _detener(self):#llama a _detener_fuente_actual y actualiza la interfaz
        self._detener_fuente_actual()
        self.barra_estado.showMessage("Detenido")
        self.boton_iniciar.setEnabled(True)
        self.boton_detener.setEnabled(False)
        self.boton_grabar.setEnabled(False)

def main():
    app = QtWidgets.QApplication([])
    pg.setConfigOption("background", "w")
    pg.setConfigOption("foreground", "k")
    ventana = VentanaPrincipal(canales=8)
    ventana.show()
    app.exec()

if __name__ == "__main__":
    main()
