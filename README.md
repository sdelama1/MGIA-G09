# MGIA-G09

**Asistente multimodal de seguridad para la verificación de EPP y la generación de documentación de SST mediante un VLM especializado con QLoRA y RAG multimodal**

Proyecto Integrador del curso Modelos Generativos de IA (ISIA-119), Universidad Privada Antenor Orrego, periodo 2026-20. Grupo 9.

El supervisor de Seguridad y Salud en el Trabajo sube una fotografía del área de trabajo y conversa con el asistente. El modelo genera, a partir de la imagen, un diagnóstico de riesgos, un acta de observación (exportable a Word) o una charla de 5 minutos. El caso de aplicación es la empresa ficticia *Agroindustrial Costa Norte S.A.C.* (La Libertad, ~500 trabajadores).

## Arquitectura

```
Fotografía ──► YOLOv8-m (pesos SH17) ──► detecciones de personas y EPP ─┐
          └──► SigLIP + FAISS (RAG) ──► 3 casos similares del dataset ──┤
                                                                         ▼
                        Qwen3-VL-4B-Instruct + adaptador QLoRA ──► diagnóstico / acta / charla
                                                                         ▼
                                     Gradio: chat, acta .docx, aprobación del supervisor
```

| Componente | Detalle |
|---|---|
| VLM generativo | Qwen3-VL-4B-Instruct (Apache 2.0), cuantizado a 4 bits NF4 |
| Ajuste fino | QLoRA: r = 16, α = 32, dropout 0,05; proyecciones q, k, v, o, gate, up, down del modelo de lenguaje; codificador visual congelado; lr 2e-4 coseno, lote efectivo 8, 1 época |
| Datos | 5 000 / 625 / 625 pares instrucción-respuesta construidos desde SH17 en 5 tareas (verificación JSON, diagnóstico, acta, charla, seguimiento) |
| RAG multimodal | `google/siglip-base-patch16-224` + FAISS `IndexFlatIP`, top-3, índice solo con escenas de entrenamiento |
| Detector y línea base | YOLOv8-m entrenado en SH17 |
| Interfaz | Gradio local (`127.0.0.1:7860`) |

## Resultados (conjunto de prueba)

Verificación de EPP (casco y chaleco ausentes, 300 recortes):

| Sistema | Precisión | Recall | F1 | JSON válido | Latencia (s) |
|---|---|---|---|---|---|
| Qwen3-VL base | 0,000 | 0,000 | 0,000 | 65,9 % | 7,9 |
| **Qwen3-VL + QLoRA** | **0,972** | **0,945** | **0,959** | **100 %** | 10,5 |
| YOLOv8-m | 0,964 | 0,945 | 0,954 | 100 % | 0,03 |

Tareas de texto (ROUGE-L):

| Tarea | Base | QLoRA |
|---|---|---|
| Diagnóstico | 0,204 | 0,863 |
| Acta | 0,204 | 0,967 |
| Charla | 0,169 | 0,984 |
| Seguimiento | 0,317 | 1,000 |

Las referencias de texto se generaron con plantillas, por lo que el ROUGE-L alto mide sobre todo el aprendizaje del formato. Las tablas, curvas y ejemplos generados están en [`resultados/`](resultados) y el informe completo en [`docs/Informe_IEEE_Grupo9.docx`](docs/Informe_IEEE_Grupo9.docx).

## Requisitos

- GPU NVIDIA con CUDA. Se probó en una RTX 3080 Laptop de 16 GB; con menos memoria puede ser necesario bajar `IMG_MAX` o `N_TRAIN_USO`.
- Python 3.13 (probado con 3.13.3) y unos 40 GB libres para el dataset, los modelos y las cachés. Todo se descarga dentro de la carpeta `cache/` del proyecto.
- Conexión a internet la primera vez: se descargan SH17 desde Kaggle, Qwen3-VL y SigLIP desde Hugging Face y los pesos de YOLO desde GitHub.
- Si Kaggle pide credenciales, coloca tu `kaggle.json` en la carpeta `.kaggle` de tu usuario o define `KAGGLE_USERNAME` y `KAGGLE_KEY`.

## Instalación

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (Linux/macOS: source .venv/bin/activate)
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

`requirements.txt` fija las versiones con las que se probó el proyecto.

En VS Code, abre `Proyecto_EPP_Grupo9.ipynb` y selecciona el kernel de `.venv`.

## Ejecución

Ejecuta las celdas en orden. La primera celda redirige todas las descargas y cachés a `./cache`, así que debe ir antes que cualquier otra.

| Bloque | Qué hace |
|---|---|
| Código 1 | Rutas, semillas y comprobación de la GPU |
| Código 2 | Descarga SH17 (Kaggle) y los pesos YOLOv8-m |
| Código 3 | Deriva el estado de EPP de cada persona y elimina duplicados (pHash) |
| Código 4 | Plantillas de las cinco tareas |
| Código 5 | Índice RAG (SigLIP + FAISS) y construcción de los pares |
| Código 6 | Carga Qwen3-VL en 4 bits y funciones de inferencia |
| Código 7 | Entrenamiento QLoRA (reanuda desde el último checkpoint si se interrumpe) |
| Código 8 | Evaluación base vs QLoRA vs YOLO, equidad por iluminación |
| Código 9 | Demo en Gradio |

Los datos procesados, el índice RAG, el adaptador LoRA y los checkpoints se guardan en `proyecto_epp/`, que no se sube al repositorio por su tamaño: la primera ejecución completa los genera. En la RTX 3080 el entrenamiento QLoRA (313 pasos) tomó unos 45 minutos; el procesamiento de SH17 y la evaluación del Código 8 también toman tiempo. Si el entrenamiento se interrumpe, al volver a ejecutar el Código 7 continúa desde el último checkpoint. En ejecuciones posteriores el notebook detecta lo que ya existe y lo carga sin repetirlo.

Para la demo, con el adaptador ya entrenado, ejecuta los Códigos 1 a 7 (el 7 solo carga el adaptador) y luego el Código 9; el Código 8 se puede omitir. En [`imagenes_demo/`](imagenes_demo) hay seis imágenes del conjunto de prueba de SH17 para probarla.

## Uso responsable

- Toda respuesta es una propuesta: el supervisor la revisa y la aprueba con el botón correspondiente, y cada aprobación queda registrada.
- Si la luminancia de la foto es menor que 80, la interfaz pide revisión manual reforzada. Con esta medida, las omisiones silenciosas en baja luz pasaron de 9,8 % a 0 % en la prueba.
- Las fotografías de trabajadores son datos personales (Ley 29733 y DS 016-2024-JUS). La demo funciona solo en local y no guarda imágenes.
- La matriz de riesgos éticos (EICE) completa está en el anexo del informe.

## Datos y licencias

- **SH17** (Ahmad y Rahimi, 2024): 8 099 imágenes y 17 clases, licencia CC BY-NC-SA 4.0. Solo se permite uso no comercial y las imágenes de `imagenes_demo/` mantienen esa licencia.
- **Qwen3-VL-4B-Instruct**: Apache 2.0.
- **SigLIP**: Apache 2.0.
- **Ultralytics YOLOv8**: AGPL-3.0.

## Integrantes

- Anton Jacinto, Giancarlos Jefferson
- De Lama Cespedes, Sergio Felix
- Muga Ponce, Franco
- Toledo Chiclayo, Diego Alonso

Docentes:

- Mg. Milton Vasquez Pari (teoría)
- Jesus Rafael Palacios Castillo (laboratorio)
