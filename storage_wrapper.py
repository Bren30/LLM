
import boto3
import os
from pathlib import Path
from botocore.exceptions import ClientError


# Inicializar cliente S3 (usa credenciales configuradas en AWS CLI o variables de entorno)
s3_client = boto3.client('s3')


def list_s3_files(bucket, prefix=''):
    try:
        print(f"📋 Listando archivos en bucket '{bucket}' con prefijo '{prefix}'...")

        response = s3_client.list_objects_v2(
            Bucket=bucket,
            Prefix=prefix
        )

        if 'Contents' not in response:
            print(f"⚠️  No se encontraron archivos en '{bucket}/{prefix}'")
            return []

        # Filtrar solo archivos reales (excluir carpetas que terminan en '/')
        files = [obj['Key'] for obj in response['Contents'] if not obj['Key'].endswith('/')]
        
        if not files:
            print(f"⚠️  No se encontraron archivos en '{bucket}/{prefix}'")
            return []
        
        print(f"✅ Se encontraron {len(files)} archivo(s)")
        for file in files:
            print(f"   - {file}")

        return files

    except ClientError as e:
        print(f"❌ Error al listar archivos: {e}")
        return []
    except Exception as e:
        print(f"❌ Error inesperado: {e}")
        return []


def download_s3_file(bucket_origen, archivo):
    try:
        print(f"🔍 Buscando '{archivo}' en '{bucket_origen}'...")
        
        # Listar todos los archivos del bucket
        response = s3_client.list_objects_v2(Bucket=bucket_origen)
        
        if 'Contents' not in response:
            print(f"❌ Bucket vacío")
            return None
        
        # Buscar el archivo (en cualquier carpeta)
        key_encontrada = None
        for obj in response['Contents']:
            if obj['Key'].endswith(archivo) or obj['Key'] == archivo: #obj = {'Key': 'folder/ejemplo2.csv.csv', 'Size': 2048}
                key_encontrada = obj['Key'] #nombre del archivo
                break
        
        if not key_encontrada: 
            print(f"❌ Archivo '{archivo}' no encontrado en el bucket")
            return None
        
        print(f"✅ Encontrado en: {key_encontrada}")
        
        # Descargar en la carpeta actual con el nombre original
        s3_client.download_file(bucket_origen, key_encontrada, archivo) #s3_client.download_file(Dónde buscar, Qué archivo buscar, Cómo guardarlo)

        print(f"✅ Descargado → {archivo}")
        
        return archivo
        
    except ClientError as e:
        print(f"❌ Error: {e}")
        return None
    except Exception as e:
        print(f"❌ Error: {e}")
        return None







def upload_to_s3(bucket_destino, archivo):
    """
    Sube un archivo local a S3 (busca el archivo en la carpeta actual).
    Lo sube a la raíz del bucket.
    
    Args:
        bucket_destino: Bucket de destino
        archivo: Nombre del archivo local a subir
    
    Returns:
        bool: True si éxito, False si falla
    """
    try:
        # Verificar que el archivo existe en la carpeta actual
        if not os.path.exists(archivo):
            print(f"❌ Archivo '{archivo}' no encontrado en carpeta actual")
            return False
        
        print(f"⬆️  Subiendo '{archivo}' a '{bucket_destino}'...")
        
        # Subir a la raíz del bucket
        s3_client.upload_file(archivo, bucket_destino, archivo)
        print(f"✅ Subido → s3://{bucket_destino}/{archivo}")
        
        return True
        
    except ClientError as e:
        print(f"❌ Error: {e}")
        return False
    except Exception as e:
        print(f"❌ Error: {e}")
        return False




def copy_s3_file(source_bucket, target_bucket, archivo):
    """
    Copia un archivo entre buckets S3 (lo busca automáticamente por nombre).
    
    Args:
        source_bucket: Bucket de origen
        target_bucket: Bucket de destino
        archivo: Nombre del archivo a buscar (puede estar en cualquier carpeta)
    
    Returns:
        bool: True si éxito, False si falla
    """
    try:
        print(f"🔍 Buscando '{archivo}' en '{source_bucket}'...")
        
        # Listar todos los archivos del bucket origen
        response = s3_client.list_objects_v2(Bucket=source_bucket)
        
        if 'Contents' not in response:
            print(f"❌ Bucket vacío")
            return False
        
        # Buscar el archivo (en cualquier carpeta)
        key_encontrada = None
        for obj in response['Contents']:
            if obj['Key'].endswith(archivo) or obj['Key'] == archivo:
                key_encontrada = obj['Key']
                break
        
        if not key_encontrada:
            print(f"❌ Archivo '{archivo}' no encontrado en el bucket")
            return False
        
        print(f"✅ Encontrado en: {key_encontrada}")
        
        # Extraer solo el nombre del archivo (sin carpetas)
        nombre_archivo = os.path.basename(key_encontrada)  # "folder/ejemplo4.csv" → "ejemplo4.csv"
        
        # Copiar usando solo el nombre del archivo (sin carpetas)
        copy_source = {'Bucket': source_bucket, 'Key': key_encontrada}
        s3_client.copy_object(CopySource=copy_source, Bucket=target_bucket, Key=nombre_archivo)
        
        print(f"✅ Copiado → s3://{target_bucket}/{nombre_archivo}")
        return True
        
    except ClientError as e:
        print(f"❌ Error: {e}")
        return False
    except Exception as e:
        print(f"❌ Error: {e}")
        return False


def delete_s3_file(bucket, key):
    """Elimina archivo"""
    try:
        s3_client.delete_object(Bucket=bucket, Key=key)
        print(f"✅ Eliminado: {key}")
        return True
    except Exception as e:
        print(f"❌ Error: {e}")
        return False