# EOD-AV: revisión y anonimización manual por lotes

`revision_manual_eodav.py` sirve para revisar los MP4 que ya pasaron por la anonimización automática (`procesamientoMCAP.py`). Permite marcar los rostros y las placas que el modelo no detectó y aplicarles **el mismo blur gaussiano** del script automático. El video corregido conserva su nombre y sus características originales. Funciona en **Windows y Ubuntu**.

Video demostrativo de la aplicación: https://drive.google.com/file/d/1NjjY0uSk0ZbYRlZsvfV6YvT8K3Qkpsha/view?usp=sharing

## Instalación

| | Windows | Ubuntu |
|---|---|---|
| Python ≥ 3.8 | python.org (Tkinter ya viene incluido) | `sudo apt install python3 python3-pip python3-tk` |
| ffmpeg / ffprobe | gyan.dev, con la carpeta `bin` agregada al PATH | `sudo apt install ffmpeg` |
| Paquetes | `py -m pip install -r requirements_revision.txt` | `python3 -m pip install -r requirements_revision.txt` |

Usa `opencv-python`, no `opencv-python-headless`, porque el visor necesita ventanas.

Para subir resultados a Hugging Face necesitas una sesión iniciada (ver [Sesión de Hugging Face](#sesión-de-hugging-face)).

## Uso de la aplicación (interfaz gráfica)

```
py revision_manual_eodav.py
```

1. Elige la carpeta del repositorio **EOD-AV** (la que contiene `sessions/`) y escribe tu nombre de revisor.
2. **Listar remoto (HF)**: muestra todo lo que hay en la rama `development`, incluidas las sesiones que todavía no tienes localmente.
3. Selecciona un segmento y pulsa **Descargar segmento**. Solo se bajan sus 3 MP4 y sus JSON (unos 3 GB).
4. Haz doble clic en una cámara (o pulsa **Revisar cámara**) para abrir el visor.
5. Al cerrar el visor:
   - si marcaste cajas, la herramienta ofrece **Renderizar**;
   - si no hacía falta corregir nada, pulsa `m` dentro del visor (o el botón **Marcar 'No requiere'**). El video no se toca y queda la nota en su JSON.
6. Cuando el segmento esté **Cerrado**, usa **Subir segmento a HF** (pide confirmación y deja elegir entre commit directo o pull request). Después usa **Liberar espacio**.

## Controles del visor

| Tecla | Acción |
|---|---|
| `d` / `a` o flechas | ±1 frame |
| `c` / `z` · `C` / `Z` | ±1 s · ±10 s |
| `ESPACIO` · `[` `]` | reproducir o pausar · cambiar velocidad (0,5x a 8x) |
| barra *Frame* | ir a cualquier frame |
| `n` / `b` | saltar al tramo siguiente o anterior con personas detectadas |
| arrastrar con el ratón | dibujar una caja nueva (`1` rostro, `2` placa) |
| clic derecho · `u` | borrar la caja bajo el cursor · deshacer la última |
| `k` y luego `i` | fijar la caja inicial e interpolar hasta la última caja del frame actual |
| `v` | copiar las cajas del frame anterior |
| `p` | vista previa del blur final |
| `+` `-` `0` | zoom sobre el cursor (útil para rostros lejanos) |
| `s` · `q` · `m` · `ESC` | guardar · guardar y salir · "No requiere" y salir · salir guardando |

El visor registra qué frames viste. Si intentas marcar "No requiere" habiendo visto menos del 95 % del video, pide una confirmación adicional.

## Cómo se modifica el video (render del video)

El MP4 automático es MPEG-4 Part 2 (`mp4v`) escrito por OpenCV, con un keyframe cada 12 frames (1 s).

1. El video se corta en bloques por keyframe **sin recodificar**.
2. Solo se recodifican los bloques que contienen cajas nuevas, con `mpeg4`. La calidad se ajusta para que esos bloques pesen aproximadamente lo mismo que los originales.
3. Los bloques se vuelven a unir sin recodificar.
4. Antes de reemplazar el archivo se verifica que el resultado tenga:
   - el mismo codec, perfil, pix_fmt, resolución, fps, time_base, pts y número de frames;
   - los frames fuera de los bloques editados **idénticos bit a bit** al original;
   - una decodificación completa sin errores.
5. Si todo está bien, el video se guarda con el **mismo nombre**. El original se conserva en `videos/.respaldo_manual/` (se puede desactivar). Si algo falla, el original no se toca.

Si vuelves a abrir un video ya corregido para agregar o borrar cajas, el nuevo render parte del respaldo original, así que no se acumula pérdida de calidad.

Además del contenedor, el flujo MPEG-4 lleva un reloj interno: un encabezado GOV con la hora de cada bloque. Los bloques recodificados continúan ese reloj (desde la v1.0.1) y la herramienta verifica que coincida frame a frame. Si no coincidiera, algunos reproductores, como el de Windows, congelarían el video y luego saltarían.

Desde la v1.0.2, los bloques también se codifican con un solo hilo. Con varios hilos, ffmpeg inserta marcadores de resincronización que no coinciden con el encabezado VOL del original, y el reproductor de Windows congela esos bloques. Antes de guardar, la herramienta comprueba que el VOL de cada bloque nuevo sea idéntico byte a byte al del original.

### Reparar videos renderizados con versiones anteriores (v1.0.0 y v1.0.1)

La v1.0.0 reiniciaba ese reloj en cada bloque recodificado, y la v1.0.0 y la v1.0.1 insertaban marcadores de resincronización. Ambos problemas producían cortes o saltos al reproducir. Para repararlos usa el botón **Diagnosticar renders** (responde "Sí" para reparar), o desde la línea de comandos:

```
python revision_manual_eodav.py diagnosticar --repo RUTA/EOD-AV --reparar --revisor tu-nombre
```

- Si el video tiene respaldo, se vuelve a renderizar desde el original con todas sus cajas.
- Si no tiene respaldo, solo se recodifican los bloques afectados, sin volver a aplicar el blur.

## Sesión de Hugging Face

Descargar no requiere sesión, porque el dataset es público. **Subir sí la requiere.**

1. Crea un token en <https://huggingface.co/settings/tokens> de tipo **Write**. Un token *Read* no permite subir.
2. En la herramienta, pulsa **Cuenta HF**, pega el token y pulsa **Iniciar sesión**. También puedes hacerlo en la terminal con `py revision_manual_eodav.py cuenta --login` o con `hf auth login`. El token se guarda con el mecanismo estándar de `huggingface_hub` (`~/.cache/huggingface/token`), no en la herramienta ni en este repositorio.
3. **Cuenta HF** muestra con qué usuario iniciaste sesión y qué rol tienes en la organización `EOD-AV`:
   - **admin / write**: puedes subir directamente a la rama `development`, o abrir un Pull Request si lo prefieres.
   - **Sin rol de escritura** (no eres miembro, o eres *contributor* o *read*): la subida se envía automáticamente como **Pull Request** contra `development`, y un administrador de `EOD-AV` debe aprobarla. Si vas a subir con frecuencia, pide rol *write* en la organización.

Antes de enviar los ~3 GB de un segmento, la herramienta comprueba la sesión y los permisos. Si algo falla, no empieza la subida y explica el motivo: token inválido, token de solo lectura, sin permisos o rama inexistente.

## Registro y auditoría

- `annotations/<camara>.manual_anon.json` (una por video): cajas con su origen (manual, interpolada o copiada), estado, revisor, frames vistos, `log_time_ns` de cada frame (sacado del JSON de detecciones, para cruzarlo con el MCAP) y el reporte del render (bloques recodificados, tamaños y SHA-256 antes y después).
- `manifests/revision_manual/revisor_<nombre>.csv`: historial de cada video cerrado. Hay un archivo por revisor, así que varias personas pueden trabajar en paralelo sin conflictos.

Estados posibles: **Pendiente**, **En progreso**, **Cajas sin aplicar**, **Anonimizado**, **No requiere**.

## Uso por línea de comandos

```
python revision_manual_eodav.py cuenta [--login | --logout]
python revision_manual_eodav.py estado --repo RUTA/EOD-AV
python revision_manual_eodav.py descargar --repo RUTA/EOD-AV --sesion eodav_20260909_163412 --segmento 001
python revision_manual_eodav.py revisar --video .../videos/arena_camera_node_enp6s0_image.mp4 --revisor tu-nombre
python revision_manual_eodav.py renderizar --video .../videos/arena_camera_node_enp6s0_image.mp4 --revisor tu-nombre
python revision_manual_eodav.py no-requiere --video .../videos/arena_camera_node_enp7s0_image.mp4 --revisor tu-nombre
python revision_manual_eodav.py subir --repo RUTA/EOD-AV --sesion ... --segmento ... --revisor tu-nombre        (simulación)
python revision_manual_eodav.py subir ... --si [--pr]                                                        (sube de verdad)
python revision_manual_eodav.py liberar --repo RUTA/EOD-AV --sesion ... --segmento ... --si
```

La configuración (ruta del repo, revisor, rama) se guarda en `~/.eodav_revision_manual/config.json`.
