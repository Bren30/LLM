from storage_wrapper import download_s3_file,upload_to_s3,list_s3_files, copy_s3_file, delete_s3_file

INPUT_BUCKET = "ragia-docs-inputt"
OUTPUT_BUCKET = "ragia-docs-output"
ARCHIVO = "ejemploss (1).csv"

# Ejecutar solo la función de listar
#print("📋 Listando archivos en el bucket...")
#list_s3_files(INPUT_BUCKET, "")

#archivo_descargado = download_s3_file(INPUT_BUCKET, ARCHIVO)


#upload_to_s3(OUTPUT_BUCKET, ARCHIVO)
#copy_s3_file(INPUT_BUCKET, OUTPUT_BUCKET, ARCHIVO)
delete_s3_file(OUTPUT_BUCKET, ARCHIVO)