# Image du moteur d'inference de la cle NCS1 :
# OpenVINO 2020.3.2 officiel (Linux, dernier a supporter le Myriad 2) + passerelle USB.
#
#   docker build -f ncs1/docker/Dockerfile -t ncs1-runtime:2020.3.2 ncs1     (depuis la racine du depot)
#
# c'est ce que fait la commande :  python -m ncs1 build
# Le contexte est le dossier du paquet ncs1 (son .dockerignore y exclut le firmware et les donnees).
#
# La cle reste branchee sur Windows : le moteur l'atteint par la passerelle libusb, qui parle
# au relais (ncs1.relay) sur l'hote. Aucun peripherique USB n'est passe au conteneur.

# Etape 1 : les en-tetes libusb exacts de la version embarquee dans le moteur.
FROM openvino/ubuntu18_runtime:2020.3.2 AS headers

# Etape 2 : compilation de la passerelle, sans la lier a libusb.
FROM ubuntu:24.04 AS build
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev binutils && rm -rf /var/lib/apt/lists/*
COPY --from=headers /usr/local/include/libusb-1.0/libusb.h /usr/include/libusb-1.0/libusb.h
COPY docker/libusb_relay.c /src/libusb_relay.c
RUN mkdir -p /out && gcc -O2 -std=gnu11 -Wall -Wextra -Werror -fPIC -shared -U_FORTIFY_SOURCE \
        -I/usr/include/libusb-1.0 -o /out/libusb_relay.so /src/libusb_relay.c \
    && echo "Versions de GLIBC requises par la passerelle :" \
    && objdump -T /out/libusb_relay.so | grep -o 'GLIBC_[0-9.]*' | sort -u

# Etape 3 : le moteur, la passerelle et le serveur d'inference.
FROM openvino/ubuntu18_runtime:2020.3.2
COPY --from=build /out/libusb_relay.so /opt/ncs1/libusb_relay.so
COPY docker/ncs_server.py /opt/ncs1/ncs_server.py
COPY rpc.py /opt/ncs1/ncs_rpc.py
ENV LD_PRELOAD=/opt/ncs1/libusb_relay.so \
    NCSD_HOST=host.docker.internal \
    NCSD_PORT=49152
EXPOSE 4999
WORKDIR /models
# L'environnement du moteur (chemins Python et bibliotheques) est celui que fixe le script officiel.
ENTRYPOINT ["/bin/bash", "-c", "source /opt/intel/openvino/bin/setupvars.sh -silent && exec python3 /opt/ncs1/ncs_server.py"]
