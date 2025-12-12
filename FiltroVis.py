import flet as ft
import cv2
import base64
import threading
import time
import numpy as np


class CameraControl:
    #Control de captura (Webcam) y estado general.

    DEFAULT_GREEN = "#90EE90"
    ACTIVE_GREEN = "#2DBE60"

    def __init__(self, page: ft.Page):
        # --- Estado ---
        self.page = page
        self.cap = None
        self.running = False
        self.current_filter = "original"
        self.thread = None
        self.first_frame_rendered = False
        self.cam_mode = None

        # --- UI base ---
        self.img = ft.Image(width=640, height=480, visible=False)
        self.loading_overlay = ft.Container(
            content=ft.Column(
                [
                    ft.ProgressRing(width=60, height=60, stroke_width=6, color="#18A558"),
                    ft.Text("Iniciando cámara...", color=ft.Colors.BLACK),
                ],
                alignment=ft.MainAxisAlignment.CENTER,
                horizontal_alignment=ft.CrossAxisAlignment.CENTER,
            ),
            alignment=ft.alignment.center,
            bgcolor=ft.Colors.WHITE,
            visible=False,
            expand=True,
        )

        # Botones de filtros (referencias)
        self.btn_original = None
        self.btn_gray = None
        self.btn_canny = None
        self.btn_blur = None
        self.btn_invert = None
        self.btn_sharp = None

        # Panel de descripción de filtros
        self.desc_text = ft.Markdown(
            value="",
            selectable=True,
            code_theme="github",
            extension_set=ft.MarkdownExtensionSet.GITHUB_WEB,
        )
        self.desc_panel = ft.Container(
            content=ft.Container(
                content=ft.Column([self.desc_text], scroll="auto"),
                expand=True,
                alignment=ft.alignment.top_left,
                padding=4,
            ),
            width=640,
            padding=12,
            bgcolor=ft.Colors.WHITE,
            border_radius=16,
            border=ft.border.all(1, ft.Colors.BLACK12),
            shadow=[ft.BoxShadow(blur_radius=18, spread_radius=1, color=ft.Colors.BLACK26, offset=ft.Offset(0, 6))],
            expand=True,
        )

        # Construcción de UI
        self._build_ui()

    # ----------------- Filtros -----------------
    def apply_filter(self, frame):
        #Aplica el filtro seleccionado.
        if self.current_filter == "gray":
            return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        elif self.current_filter == "canny":
            return cv2.Canny(frame, 100, 200)
        elif self.current_filter == "blur":
            return cv2.GaussianBlur(frame, (15, 15), 0)
        elif self.current_filter == "invert":
            return cv2.bitwise_not(frame)
        elif self.current_filter == "sharpened":
            kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
            return cv2.filter2D(frame, -1, kernel)
        return frame

    # ----------------- Captura -----------------
    def _capture_webcam(self):
        #Bucle de captura para Webcam.
        while self.running and self.cap.isOpened():
            ret, frame = self.cap.read()
            if not ret:
                break
            frame = self.apply_filter(frame)
            if len(frame.shape) == 2:
                frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
            _, buffer = cv2.imencode(".jpg", frame)
            self.img.src_base64 = base64.b64encode(buffer).decode("utf-8")
            if not self.first_frame_rendered:
                self.first_frame_rendered = True
                self.img.visible = True
                self.loading_overlay.visible = False
            self.page.update()
            time.sleep(0.01)
        if self.cap is not None:
            self.cap.release()

    # ----------------- Acciones cámara -----------------
    def activate_camera(self, e):
        #Activa la cámara seleccionada.
        try:
            self.running = True
            self.first_frame_rendered = False
            self.loading_overlay.visible = True
            self.img.visible = False
            self.page.update()

            if self.cam_mode and self.cam_mode.startswith("Webcam"):
                index = int(self.cam_mode.split(" ")[1])
                self.cap = cv2.VideoCapture(index)
                if not self.cap.isOpened():
                    raise Exception(f"No se pudo acceder a la {self.cam_mode}")
                self.thread = threading.Thread(target=self._capture_webcam, daemon=True)
            else:
                raise Exception("No hay dispositivo seleccionado")

            self.thread.start()
        except Exception as ex:
            self.loading_overlay.visible = False
            self.page.update()
            dlg = ft.AlertDialog(title=ft.Text("Error"), content=ft.Text(str(ex)))
            self.page.open(dlg)

    def deactivate_camera(self, e):
        #Detiene la captura y oculta imagen.
        self.running = False
        if self.thread is not None:
            self.thread.join(timeout=1.0)
        if self.cap is not None:
            self.cap.release()
        self.img.visible = False
        self.loading_overlay.visible = False
        self.page.update()

    def exit(self, e):
        #Cierra hilos y la ventana.
        self.running = False
        if self.thread is not None:
            self.thread.join(timeout=1.0)
        self.page.window.close()

    # ----------------- UI Helpers -----------------
    def _mark_active(self, active_btn):
        #Colorea botones de filtros (activo/inactivo).
        for b in [
            self.btn_original,
            self.btn_gray,
            self.btn_canny,
            self.btn_blur,
            self.btn_invert,
            self.btn_sharp,
        ]:
            if b is not None:
                b.bgcolor = self.DEFAULT_GREEN
        if active_btn is not None:
            active_btn.bgcolor = self.ACTIVE_GREEN

    # ----------------- Acciones de filtro (texto + estado) -----------------
    def set_filter_original(self, e):
        self.current_filter = "original"
        self._mark_active(self.btn_original)
        self.desc_text.value = (
            """# Original\n**Descripción:** Imagen sin procesamiento adicional.\n\n"""
        )
        self.page.update()

    def set_filter_gray(self, e):
        self.current_filter = "gray"
        self._mark_active(self.btn_gray)
        self.desc_text.value = (
            """# Grayscale (Escala de grises)
            \n**Descripción:** 
            Es una transformación que convierte una imagen de color (3 canales BGR) a una imagen de un solo canal en escala de grises, donde cada píxel representa solo la intensidad de la luz.
            Utiliza una fórmula ponderada que imita la percepción del ojo humano, que es más sensible al verde y menos al azul.
            \n```python\nGris = (0.299 * Valor_Rojo) + (0.587 * Valor_Verde) + (0.114 * Valor_Azul)\n```\n\n```python\ngris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)\n```"""
        )
        self.page.update()

    def set_filter_canny(self, e):
        self.current_filter = "canny"
        self._mark_active(self.btn_canny)
        self.desc_text.value = (
            """# Canny (Detección de bordes)
            \n**Descripción:** 
            Combina la detección de bordes basada en gradientes con lógica avanzada para garantizar que los bordes detectados sean finos, estén conectados y sin ruido.
            El filtro Canny es un algoritmo de detección de bordes desarrollado por John F. Canny en 1986. Es ampliamente utilizado en procesamiento de imágenes y visión por computadora.
            Esto se logra aplicando un filtro Gaussiano para reducir el ruido, definido por:
            \n ![](assets/gaussian.png)
            \nAdemas se calcula magnitudes y direcciones del gradiente usando operadores Sobel:
            \n**Fórmula de Magnitud:**
            \n ![](assets/magnitud.png)
            \n**Fórmula de Dirección:**
            \n ![](assets/direccion.png)
            \nManteniendo solo los píxeles que son máximos locales en la dirección del gradiente.
            \n**Código:**
            \n```python\nedges = cv2.Canny(frame, 100, 200)\n```"""
        )
        self.page.update()

    def set_filter_blur(self, e):
        self.current_filter = "blur"
        self._mark_active(self.btn_blur)
        self.desc_text.value = (
            """# Blur (Desenfoque Gaussiano)
            \n**Descripción:** 
            El desenfoque, también conocido como suavizado, es una operación fundamental en el procesamiento de imágenes que busca reducir el detalle y el ruido en una imagen.
            Se utiliza a menudo como paso de preprocesamiento en tareas como la detección de bordes, el reconocimiento de objetos o incluso en efectos artísticos como suavizar una foto.
            \nMatemáticamente se define como:
            \n ![](assets/gaussian.png)
            \nPropiedades:
            \n- Suavizado isotrópico (igual en todas direcciones).
            \n- Preserva mejor los bordes que otros filtros de suavizado.
            \n- Elimina ruido de alta frecuencia.
            \n**Código:**
            \n```python\nblur = cv2.GaussianBlur(frame, (15, 15), 0)\n```"""
        )
        self.page.update()

    def set_filter_invert(self, e):
        self.current_filter = "invert"
        self._mark_active(self.btn_invert)
        self.desc_text.value = (
            """# Invert (Invertir colores)
            \n**Descripción:** 
            Una transformación que crea el negativo de la imagen, invirtiendo todos los valores de color.
            \n**¿Cómo funciona?**\nOpera a nivel de bits sobre cada canal de color (B, G, R) de cada píxel usando la operación NOT. Matemáticamente, para un valor de píxel X (entre 0 y 255), el nuevo valor es 255 - X.
            \n- El blanco (255) se convierte en negro (0).
            \n- El negro (0) se convierte en blanco (255).
            \nLos colores intermedios se transforman en su complementario.\nPara cada píxel en cada canal:
            \n ![](assets/invertir.png)
            \nFundamento en álgebra booleana: La operación es equivalente a NOT bit a bit:\n```python\nNOT(11110000) = 00001111\n```
            \n**Código:**
            \n```python\ninvertido = cv2.bitwise_not(frame)\n```"""
        )
        self.page.update()

    def set_filter_sharpened(self, e):
        self.current_filter = "sharpened"
        self._mark_active(self.btn_sharp)
        self.desc_text.value = (
            """# Sharpened (Enfoque)
            \n**Descripción:** 
            El enfoque realiza los bordes y los detalles finos de una imagen, haciéndola parecer más nítida y definida.
            Para lograr esto, se utiliza un núcleo de convolución que hace dos cosas simultáneamente:
            \n1.- Conserva el píxel central con un peso positivo.
            \n2.- Resta la influencia de los píxeles circundantes utilizando pesos negativos.
            \n Matemáticamente, en forma discreta, la convolución en un punto (x,y)(x, y)(x,y) se define como:
            ![](assets/sharpened.png)
            \ndónde:
            \n- G(x,y)G(x, y)G(x,y) es el valor del píxel de salida en (x,y)(x, y)(x,y) 
            \n- I(x,y)I(x, y)I(x,y) es el valor del píxel de entrada en (x,y)(x, y)(x,y)
            \n- K(i,j)K(i, j)K(i,j) es el valor del kernel en (i,j)(i, j)(i,j)
            \n- k define el tamaño del núcleo (para una matriz (2k+1)×(2k+1))
            \n**Ejemplo de un núcleo de convolución Afilado 3×3:**
            ![](assets/sharp_matriz.png)
            \n¿Por qué estos números? La lógica es brillante:
            \n- El centro (5): Tiene un peso positivo y grande. Su trabajo es amplificar el píxel actual.
            \n- Los vecinos (-1): Tienen pesos negativos. Su trabajo es restar o suprimir la influencia de los píxeles que lo rodean.
            \n**Código:**
            \n```python\nimport numpy as np\nkernel = np.array([[0, -1, 0],\n                   [-1, 5, -1],\n                   [0, -1, 0]], dtype=np.float32)\nsharpened = cv2.filter2D(frame, -1, kernel)\n```"""
        )
        self.page.update()

    # ----------------- Dispositivos -----------------
    def _list_devices(self, max_index=10):
        #Detecta webcams locales.
        devices = []
        for i in range(max_index):
            cap = cv2.VideoCapture(i)
            if cap.isOpened():
                devices.append(f"Webcam {i}")
                cap.release()
        return devices

    def _change_mode(self, e):
        self.cam_mode = e.control.value

    # ----------------- UI -----------------
    def _build_ui(self):
        #Construye la interfaz en clases.
        page = self.page
        page.title = "FiltroVision - Filtros en Tiempo Real"
        page.window.width = 900
        page.window.height = 700
        page.theme_mode = ft.ThemeMode.LIGHT
        page.bgcolor = ft.Colors.WHITE
        page.window_icon="assets/icon.png"
        btn_style = dict(bgcolor=self.DEFAULT_GREEN, color=ft.Colors.BLACK)
        cam_btn_style = dict(bgcolor="#333333", color=ft.Colors.WHITE)
        panel_bg = ft.Colors.WHITE
        panel_radius = 16
        panel_border = ft.border.all(1, ft.Colors.BLACK12)
        panel_shadow = [
            ft.BoxShadow(
                blur_radius=18, spread_radius=1, color=ft.Colors.BLACK26, offset=ft.Offset(0, 6)
            )
        ]

        BTN_WIDTH_SMALL = 130
        BTN_HEIGHT = 40

        # Dispositivos
        devices = self._list_devices()
        self.cam_mode = devices[0] if devices else None

        mode_selector = ft.Dropdown(
            options=[ft.dropdown.Option(d) for d in devices],
            value=self.cam_mode,
            on_change=self._change_mode,
            width=200,
        )

        # Top bar
        top_bar = ft.Container(
            content=ft.Row(
                [
                    ft.ElevatedButton(
                        "Activar Cámara", on_click=self.activate_camera, icon=ft.Icons.VIDEOCAM, **cam_btn_style
                    ),
                    ft.ElevatedButton(
                        "Desactivar Cámara",
                        on_click=self.deactivate_camera,
                        icon=ft.Icons.VIDEOCAM_OFF,
                        **cam_btn_style,
                    ),
                    mode_selector,
                    ft.Container(expand=1),
                    ft.ElevatedButton(
                        "Salir",
                        on_click=self.exit,
                        icon=ft.Icons.EXIT_TO_APP,
                        bgcolor="#F28B82",
                        color=ft.Colors.BLACK,
                        height=BTN_HEIGHT,
                    ),
                ],
                alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
            ),
            padding=12,
            bgcolor=panel_bg,
            border_radius=panel_radius,
            border=panel_border,
            shadow=panel_shadow,
            margin=ft.margin.only(left=12, right=12, top=12, bottom=8),
        )

        # Botones filtros
        self.btn_original = ft.ElevatedButton(
            "Original",
            on_click=self.set_filter_original,
            icon=ft.Icons.CAMERA_ALT,
            width=BTN_WIDTH_SMALL,
            height=BTN_HEIGHT,
            **btn_style,
        )
        self.btn_gray = ft.ElevatedButton(
            "Grises",
            on_click=self.set_filter_gray,
            icon=ft.Icons.GRAIN,
            width=BTN_WIDTH_SMALL,
            height=BTN_HEIGHT,
            **btn_style,
        )
        self.btn_canny = ft.ElevatedButton(
            "Canny",
            on_click=self.set_filter_canny,
            icon=ft.Icons.BORDER_STYLE,
            width=BTN_WIDTH_SMALL,
            height=BTN_HEIGHT,
            **btn_style,
        )
        self.btn_blur = ft.ElevatedButton(
            "Blur",
            on_click=self.set_filter_blur,
            icon=ft.Icons.BLUR_ON,
            width=BTN_WIDTH_SMALL,
            height=BTN_HEIGHT,
            **btn_style,
        )
        self.btn_invert = ft.ElevatedButton(
            "Invert",
            on_click=self.set_filter_invert,
            icon=ft.Icons.INVERT_COLORS,
            width=BTN_WIDTH_SMALL,
            height=BTN_HEIGHT,
            **btn_style,
        )
        self.btn_sharp = ft.ElevatedButton(
            "Sharpened",
            on_click=self.set_filter_sharpened,
            icon=ft.Icons.AUTO_FIX_HIGH,
            width=BTN_WIDTH_SMALL,
            height=BTN_HEIGHT,
            **btn_style,
        )

        filters_row = ft.Row(
            controls=[
                self.btn_original,
                self.btn_gray,
                self.btn_canny,
                self.btn_blur,
                self.btn_invert,
                self.btn_sharp,
            ],
            spacing=10,
            run_spacing=10,
            alignment=ft.MainAxisAlignment.START,
            wrap=True,
            vertical_alignment=ft.CrossAxisAlignment.START,
        )

        filters_tab_content = ft.Container(
            content=ft.Column([filters_row, ft.Container(height=8), self.desc_panel], spacing=8, alignment=ft.MainAxisAlignment.START, expand=True),
            width=640,
            padding=12,
            bgcolor=panel_bg,
            border_radius=panel_radius,
            border=panel_border,
            shadow=panel_shadow,
            expand=True,
        )

        tabs = ft.Tabs(
            selected_index=0,
            indicator_color="#90EE90",
            divider_color=ft.Colors.BLACK12,
            tabs=[ft.Tab(text="Filtros", content=filters_tab_content, tab_content=ft.Text("Filtros", color=ft.Colors.BLACK))],
            expand=1,
        )

        right_panel = ft.Container(
            content=ft.Column([tabs], alignment=ft.MainAxisAlignment.START, expand=True),
            padding=16,
            bgcolor=panel_bg,
            border_radius=panel_radius,
            border=panel_border,
            shadow=panel_shadow,
            margin=ft.margin.only(left=12, right=12),
            expand=True,
            clip_behavior=ft.ClipBehavior.NONE,
        )

        camera_inner = ft.Stack(
            [
                ft.Container(bgcolor=ft.Colors.WHITE, expand=True),
                ft.Container(content=self.img, padding=8, alignment=ft.alignment.center, expand=True),
                self.loading_overlay,
            ],
            expand=True,
        )

        camera_panel = ft.Container(
            content=camera_inner,
            bgcolor=panel_bg,
            border_radius=panel_radius,
            border=panel_border,
            shadow=panel_shadow,
            padding=8,
            margin=ft.margin.only(left=4, right=4),
            alignment=ft.alignment.center,
            expand=True,
        )

        main_row = ft.ResponsiveRow(
            controls=[
                ft.Container(content=camera_panel, col={"xs": 12, "md": 7}, expand=True),
                ft.Container(content=right_panel, col={"xs": 12, "md": 5}, expand=True),
            ],
            expand=True,
            vertical_alignment=ft.CrossAxisAlignment.START,
            alignment=ft.MainAxisAlignment.START,
        )

        layout = ft.Column([top_bar, main_row], expand=True)
        page.add(layout)

        # Botón "Original" activo por defecto
        self._mark_active(self.btn_original)

        # Cierre limpio
        def on_window_event(e: ft.WindowEvent):
            if e.data == "close":
                self.exit(e)

        page.window.on_event = on_window_event


def main(page: ft.Page):
    CameraControl(page)


if __name__ == "__main__":
    # ft.app(target=main,view=ft.AppView.WEB_BROWSER, port=8550)
    ft.app(target=main)

# pyinstaller --onefile --windowed --add-data "assets/*;assets" --icon=assets/icon.ico app_filtros.py
# pyinstaller --onefile --windowed --hidden-import=flet --hidden-import=flet.core --hidden-import=flet.runtime --hidden-import=cv2 --hidden-import=cv2.data --add-data "assets/*;assets" --icon=assets/icon.ico app_filtros.py
