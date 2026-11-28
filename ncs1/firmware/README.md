# Firmware de la clé

`usb-ma2450.mvcmd` : le firmware que le bootloader de la clé (Myriad 2, `03e7:2150`) charge
au démarrage, et qui la fait réapparaître en `03e7:f63b`.

- **Origine** : image Docker officielle `openvino/ubuntu18_runtime:2020.3.2`, fichier
  `/opt/intel/openvino_2020.3.355/deployment_tools/inference_engine/lib/intel64/usb-ma2450.mvcmd`,
  recopié tel quel. C'est un binaire d'Intel, distribué ici en l'état.
- **Taille** : 1 795 780 octets.
- **SHA-256** : `0b068c61eaf25959b2e5b66f4ba8c4de4bf4215cdf02fce30ffdb6b9a7fe13d5`
  (`ncs1 build` vérifie cette empreinte).

Le moteur d'inférence n'utilise pas cette copie : il charge le firmware de sa propre image,
par le relais et la passerelle. Ce fichier ne sert qu'au démarrage direct depuis Windows
(`ncs1.device.boot`), un diagnostic sans Docker.

Pour le retrouver depuis l'image, sans ce dépôt :

```
docker create --name ncs1-fw openvino/ubuntu18_runtime:2020.3.2
docker cp ncs1-fw:/opt/intel/openvino_2020.3.355/deployment_tools/inference_engine/lib/intel64/usb-ma2450.mvcmd .
docker rm ncs1-fw
```
