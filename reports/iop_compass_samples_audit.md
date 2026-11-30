# Auditoria de IOP-Compass Samples
Fecha de auditoria: 2026-11-29.

## 1. Integridad del archivo
Original leido exclusivamente desde D:/USER/Downloads/IOP-Compass-v4_Samples.zip.
Tamano del ZIP: 240915237 bytes (229.755 MiB).
Suma de tamanos comprimidos de entradas: 240906831 bytes.
Suma descomprimida: 242283246 bytes (231.059 MiB).
SHA-256: f34d7d9df69ce09abadc6fabd5a7afb0468a37476cdedb10e4bb68c3cdf5b571
zipfile.ZipFile.testzip() devolvio None: CRC de todas las entradas correcto.
51 archivos, cero entradas de directorio explicitas. 25 .png, 25 .json, 1 .txt.
Sin nombres duplicados ni rutas absolutas, traversal .. o componentes con dos puntos.
CRC verifica integridad interna; el SHA-256 es una huella local, sin checksum publicado para confirmar procedencia.

## 2. Estructura comprobada mediante el indice
Raiz interna IOP-Compass-v3, discrepante con v4 en el nombre del ZIP.
Cinco carpetas Patient_* y cinco pares PNG/JSON por carpeta.
Vistas nominales Center, Down, Upper, Left y Right.
Los 25 nombres base PNG tienen JSON homonimo y viceversa.
Estas son cantidades de entradas y agrupaciones nominales. La identidad real de pacientes y la correspondencia semantica de anotaciones permanecen pendientes.
No existen CSV, mascaras raster separadas, README o manifiestos de particiones en el indice. Las extensiones PNG/JSON no certifican por si solas formatos y contenido.
Documento encontrado: IOP-Compass-v3/LICENSE_AND_CITATION.txt.
No se extrajo contenido. CRC descomprime bytes en memoria sin interpretar imagenes.

## 3. Evidencia legal y limite de esta auditoria
El TXT remite a:
https://ditto.ing.unimore.it/iop-compass/license/
https://ditto.ing.unimore.it/iop-compass/cite/
https://ditto.ing.unimore.it/iop-compass/cite/?format=bibtex
Indica que los enlaces conducen a la licencia/citacion vigentes y pide leerla antes del uso. No incorpora el texto completo ni una version inmutable.

La consulta directa del enlace license mediante urllib produjo HTTP 403. cite redirigio a la pagina principal, cuyo HTML declara Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International y enlaza:
https://creativecommons.org/licenses/by-nc-sa/4.0/
Esto identifica una licencia del portal para el dataset. Las condiciones particulares de descarga autenticada siguen sin verificar.

Condiciones generales verificadas de CC BY-NC-SA 4.0:
- Compartir/adaptar bajo atribucion, indicacion de cambios, uso no comercial y ShareAlike para adaptaciones distribuidas.
- Uso comercial no concedido por esta licencia.
- Investigacion academica: debe cumplir la condicion no comercial; el nombre academico por si solo no resuelve el fin del uso.
- Entrenamiento de modelos: la licencia resumida no establece clausulas especificas sobre ML. Falta confirmar el alcance del proyecto y condiciones particulares.
- Distribucion de pesos derivados: no se ha verificado una autorizacion especifica ni determinado el tratamiento juridico de dichos pesos.
- Privacidad: CC advierte que otros derechos, incluidos privacidad y publicidad, pueden requerir permisos adicionales. No se han verificado consentimiento ni condiciones clinicas especificas.
- Pediatria: evidencia de inclusion/exclusion desconocida. No se deducen edades de FDI.

Fuente oficial del dataset:
https://ditto.ing.unimore.it/iop-compass/
El portal describe investigacion de segmentacion y analisis multivista y procedencia Bite2Text.
Repositorio consultado:
https://github.com/AImageLab-zip/IOP-Compass
El README distingue condiciones de codigo y pesos de componentes externos. Esas condiciones no sustituyen las del dataset.

Decision de alcance: ante las condiciones particulares inaccesibles y el uso no comercial pendiente de delimitar para DentaIA Kids, se detuvo la inspeccion de JSON clinicos. Esta decision cumple la instruccion del usuario de detener procesamiento ante permisos ambiguos. No afirma que toda investigacion local este prohibida.

## 4. Estadisticas de anotaciones pendientes
No se leyeron JSON clinicos ni se decodificaron PNG. Resoluciones, esquema exacto, FDI, contornos, cantidad de dientes, validez de anotaciones y denticion temporal/permanente/mixta no determinados.
El indice no demuestra COCO. El formato propio mencionado en documentacion previa es una hipotesis a contrastar con este archivo.

## 5. Compatibilidad y diseno provisional del conversor
El adaptador local exige documento COCO con images/categories/annotations, categoria unica tooth, cajas XYWH, segmentaciones por instancia y dimensiones congruentes. FDI se conserva mediante metadata().
Una futura conversion debera:
1. Conservar el ZIP original y registrar SHA-256, version declarada y raiz interna por separado.
2. Leer pares por ruta relativa ordenada y comprobar carpeta de paciente, vista y dimensiones.
3. Crear IDs deterministas con tabla de correspondencia a archivo e identificador original.
4. Generar una anotacion por instancia dental; conservar sus componentes juntos sin fusionar instancias que compartan FDI.
5. Emitir category_id=1 tooth; mantener FDI original y normalizado, paciente, vista, dimensiones y procedencia separados.
6. Si hay mascara fuente, codificarla como RLE sin perdida de pixeles. Si hay contornos, definir convencion de rasterizacion, agujeros y coordenadas antes de convertir; conservar contornos originales.
7. Derivar bbox XYWH y area de la mascara, conservando valores originales y discrepancias.
8. Validar limites, vacios, referencias, topologia y round-trip. Comparar contra ejemplos fuente autorizados.
9. Guardar hashes de anotaciones, version del conversor y manifiesto de conversion.
La preservacion sin perdida de identidad solo puede confirmarse al revisar IDs/grupos reales. No se ha implementado ni ejecutado conversion.

## 6. Cambios minimos futuros en ejecutores
scripts/train.py actualmente ejecuta un paso sintetico y escribe runs/smoke/last.pt.
Agregar posteriormente un modo real explicito que consuma TOML validado, CocoDataset, collate_instances y model_target; conservar entrada smoke. Implementar particiones por paciente y verificacion automatica de intersecciones y duplicados.
Usar exclusivamente pesos locales autorizados con hash y procedencia, cargando backbone/cabezas de forma compatible con dos clases. Rechazar descargas implicitas.
Configurar semilla, AMP, optimizador y limites por corrida; medir pico asignado/reservado de VRAM y registrar OOM.
Versionar checkpoints por corrida y paso con publicacion atomica sin sobrescritura. Incluir modelo, optimizador, scaler, RNG, progreso, sampler, configuracion y hashes de datos/splits; probar reanudacion.
scripts/evaluate.py actualmente valida el informe smoke. Agregar evaluacion sobre particion fijada con Mask AP, Dice e IoU existentes, mapeo de IDs/categorias y mascaras a resolucion original. Registrar umbrales y convencion de emparejamiento.
scripts/predict.py actualmente usa imagen sintetica. Agregar lectura autorizada y salida por instancia con metadatos; evitar mezclar prediccion con referencias.
Registrar configuracion efectiva, versiones, dataset/split/checkpoint hashes, perdidas y metricas por corrida. Mantener test independiente de seleccion de hiperparametros.
La configuracion train_initial.toml sigue siendo una propuesta aun no consumida por train.py. El limite actual del modelo de 10 detecciones corresponde al smoke y debe parametrizarse para experimentos dentales.

## 7. Pruebas y archivos
Comando ejecutado:
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
Resultado: 16 ejecutadas, 16 aprobadas, 0 fallidas, 0 omitidas; 0.300 s reportados por unittest.
Advertencia DeprecationWarning de pycocotools/NumPy sobre __array__ y copy. No hubo fallos.
Las cifras AP impresas son fixtures sinteticos, sin evidencia de rendimiento clinico.
Solo se genera este informe. Ningun modulo, prueba, configuracion, checkpoint o ZIP fue modificado.

## 8. Bloqueantes y proximo paso
Obtener las condiciones de descarga aceptadas o una copia accesible de la licencia especifica y aclarar si el uso propuesto es investigacion no comercial o requiere permiso comercial. Aclarar tambien la discrepancia v4/v3.
Con esos puntos resueltos y nueva autorizacion, inspeccionar JSON y cabeceras PNG dentro del ZIP, sin mostrar imagenes, para cerrar esquema, FDI, pacientes y diseno de conversion.
Cinco agrupaciones de muestra pueden servir para integracion tecnica; la validacion cientifica y pediatrica requiere diseno de cohortes y particiones justificadas sobre datos suficientes.
Auditoria detenida en este punto.


## Actualizacion de continuidad
El usuario ha confirmado finalidad academica, experimental y no comercial USIL. El bloqueo previo por alcance comercial indefinido queda superado. Consultar academic_scope_audit.md para inspeccion local autorizada y evidencia actual. Los resultados anteriores se conservan como registro historico.
