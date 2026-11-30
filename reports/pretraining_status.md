# Preparacion previa al entrenamiento
Fecha: 2026-11-29.

## Estado inspeccionado
El laboratorio contiene el smoke funcional anterior, adaptador COCO, auditoria y pruebas. No existe directorio .git; no hay un historial Git local con el que comparar cambios. pycocotools no esta instalado segun importlib.metadata. La prueba anteriormente omitida sigue omitida en la ejecucion actual; no se encontro evidencia local de su ejecucion satisfactoria previa.

Busqueda limitada al proyecto y a Descargas configurada en Windows (D:/USER/Downloads). IOP-Compass-v4_Samples.zip no fue encontrado. La ruta C:/Users/USER/Downloads no existe. No se inspeccionaron imagenes ni contenido clinico.

## Preparado
configs/train_initial.toml propone Mask R-CNN ResNet-50-FPN, fondo/tooth, batch 1, lado corto 512, maximo 768, AMP, workers 0, SGD 0.001, clipping 5, presupuesto orientativo de 9216 MiB y checkpoints cada 50 pasos y fin de epoca. Maximo propuesto de una epoca para el primer experimento, pendiente de autorizacion. Parametros escogidos conservadoramente; su memoria real aun no se ha medido.
La configuracion es una propuesta declarativa. El ejecutor train.py actual sigue siendo exclusivamente sintetico y no consume este TOML. Falta implementar el ejecutor real con estos controles antes de entrenar. No pasar este archivo a train.py, cuyo contrato es el de smoke.toml.

Para recuperacion real: crear directorio exclusivo por corrida, checkpoint numerado sin reemplazo, escritura temporal y publicacion atomica sin sobrescritura. Guardar modelo, optimizador, scaler AMP, scheduler si se usa, paso/epoca, RNG Python/NumPy/CPU/CUDA, orden del sampler y cursor, hash del dataset y particiones, configuracion y versiones. Reanudar primero desde limite de epoca; recuperacion exacta intermedia exige restaurar orden/cursor. El checkpoint.py existente fue escrito para smoke, etiqueta synthetic=True y sustituye el destino: requiere adaptacion antes del ejecutor real. No se ha llamado durante esta fase.

## Metricas
src/dentatoothseg/metrics.py implementa:
- Mask AP mediante COCOeval segm, IoU 0.50:0.05:0.95, AP50 y AP75. Requiere pycocotools; prueba preparada y omitida.
- Dice e IoU con mascaras binarias en resolucion original y matching uno-a-uno por score, IoU >=0.5. Filtrar score >=0.5 y umbral de mascara 0.5. Sumar aportes de matches y dividir por TP+FP+FN; instancias sin pareja aportan cero. Reportar TP, FP, FN y denominador para agregar el dataset sumando numeradores y denominadores.
- Cuando prediccion y referencia estan vacias devuelve None. AP sin referencias devuelve None.
Esta convencion penalizada de Dice/IoU debe identificarse en publicaciones; difiere de promediar solo parejas detectadas.
La entrada AP requiere resultados COCO con RLE y scores, IDs y categorias alineados. Preparacion de resultados y conexion al ejecutor real pendientes.
Referencia: https://raw.githubusercontent.com/cocodataset/cocoapi/master/PythonAPI/pycocotools/cocoeval.py

## Pruebas ejecutadas
python -B -m unittest discover -s tests -v
16 pruebas descubiertas, 14 aprobadas, 2 omitidas (COCO poligonos/RLE comprimido y Mask AP).
Las pruebas nuevas son sinteticas y verifican perfectos, duplicados, omisiones, vacios y solapamiento parcial. No son mediciones de calidad dental.

## Segmentacion y validacion pediatrica
La segmentacion general mide delimitacion por instancia tooth. No establece identificacion FDI ni rendimiento en dientes temporales, mixtos, erupcion o denticion pediatrica. Para validacion pediatrica se necesita poblacion infantil identificable con metadatos adecuados, referencias expertas, particiones por paciente y analisis por denticion/edad/vista, con incertidumbre agrupada por paciente. La representacion pediatrica y licencia de la muestra v4 no estan verificadas.

## Autorizaciones y bloqueantes
1. Autorizar instalacion de pycocotools==2.0.11 desde PyPI y ejecutar las dos pruebas pendientes.
2. Facilitar la muestra en el proyecto o indicar su ruta exacta en Descargas. Inspeccionar primero estructura y documentos legales.
3. Verificar licencia y conceder autorizacion explicita para procesamiento local de la muestra. Esta fase no concede uso de imagenes clinicas.
4. Inspeccionar anotaciones autorizadas y verificar conversion, FDI, instancias, pacientes y particiones sin fuga. Conservar archivo original y hashes.
5. Implementar ejecutor real que consuma la configuracion, mida memoria y guarde checkpoints recuperables sin reemplazar existentes. Probar recuperacion y evaluacion en fixtures.
6. Autorizar alcance del primer entrenamiento (datos, inicializacion, duracion). La inicializacion propuesta es aleatoria; pesos preentrenados requieren autorizacion especifica.


## Actualizacion de continuidad
El usuario ha confirmado finalidad academica, experimental y no comercial USIL. El bloqueo previo por alcance comercial indefinido queda superado. Consultar academic_scope_audit.md para inspeccion local autorizada y evidencia actual. Los resultados anteriores se conservan como registro historico.
