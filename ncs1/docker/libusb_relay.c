/*
 * Passerelle libusb vers le relais USB de Windows (protocole : ncs1/usbproto.py).
 *
 * Le moteur d'inference de la cle (OpenVINO 2020.3, plugin Myriad) n'existe que pour Linux
 * et parle au materiel par libusb. Dans un conteneur Docker sur Windows il n'y a pas de
 * port USB accessible : chargee par LD_PRELOAD, cette bibliotheque implemente les fonctions
 * libusb utilisees par le pilote en les transmettant, par TCP, au relais qui tourne sur
 * Windows (lui seul peut parler a la cle, par WinUSB, sans privilege).
 *
 * Seules les fonctions synchrones sont rellement relayees : c'est tout ce dont le pilote
 * se sert. Le reste renvoie "non supporte", pour qu'un autre appelant echoue proprement.
 *
 * Les petites ecritures sont acquittees d'avance (voir « Ecritures acquittees d'avance ») : une
 * inference fait une vingtaine d'allers-retours jusqu'au relais, a environ une milliseconde chacun.
 *
 * Compilation, avec les en-tetes de la libusb embarquee dans le moteur, sans la lier :
 *   gcc -O2 -std=gnu11 -fPIC -shared -I/usr/include/libusb-1.0 -o libusb_relay.so libusb_relay.c
 */
#define _GNU_SOURCE
#include <libusb.h>

#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/uio.h>
#include <time.h>
#include <unistd.h>

enum {
    OP_LIST = 1, OP_OPEN = 2, OP_CLOSE = 3, OP_BULK_OUT = 4, OP_BULK_IN = 5,
    OP_CONTROL = 6, OP_ABORT = 7, OP_PING = 8, OP_ATTACH = 9
};

#define NO_TIMEOUT 0xFFFFFFFFu /* delai infini : libusb note 0 */
#define CHUNK 262144u          /* taille d'une requete de transfert en masse au relais */
#define MAX_PORTS 7

static int logging;
static uint64_t session;                /* identifie ce processus aupres du relais */
static int control_socket = -1;         /* connexion de controle : sa fermeture libere, cote relais, tout ce que ce processus a ouvert */
static __thread int worker_socket = -1; /* une connexion par fil d'execution, gardee et reutilisee */

#define LOG(...) do { if (logging) fprintf(stderr, "[libusb_relay] " __VA_ARGS__); } while (0)

struct libusb_device {
    int references;
    uint16_t vendor, product, release;
    uint8_t ports[MAX_PORTS];
    uint8_t port_count;
    uint8_t descriptor[18];
    uint8_t *configuration; /* descripteur de configuration brut */
    int configuration_length;
    char instance[128];
};

struct libusb_device_handle {
    uint32_t relay; /* poignee cote relais */
    libusb_device *device;
};

struct libusb_context {
    char unused;
};

/* ---------------------------------------------------------------------------------------------- */
/* Transport                                                                                       */
/* ---------------------------------------------------------------------------------------------- */

static uint32_t get32(const uint8_t *p) {
    return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}

static uint16_t get16(const uint8_t *p) {
    return (uint16_t)(p[0] | p[1] << 8);
}

static uint8_t *put32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)v;
    p[1] = (uint8_t)(v >> 8);
    p[2] = (uint8_t)(v >> 16);
    p[3] = (uint8_t)(v >> 24);
    return p + 4;
}

static uint8_t *put16(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)v;
    p[1] = (uint8_t)(v >> 8);
    return p + 2;
}

static uint8_t *put64(uint8_t *p, uint64_t v) {
    return put32(put32(p, (uint32_t)v), (uint32_t)(v >> 32));
}

static int connect_relay(void) {
    const char *host = getenv("NCSD_HOST");
    const char *port = getenv("NCSD_PORT");
    if (!host || !*host) {
        host = "host.docker.internal";
    }
    if (!port || !*port) {
        port = "49152";
    }
    struct addrinfo hints, *found = NULL;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    if (getaddrinfo(host, port, &hints, &found) != 0 || found == NULL) {
        LOG("hote %s introuvable\n", host);
        return -1;
    }
    int fd = socket(found->ai_family, found->ai_socktype, found->ai_protocol);
    if (fd >= 0 && connect(fd, found->ai_addr, found->ai_addrlen) != 0) {
        close(fd);
        fd = -1;
    }
    freeaddrinfo(found);
    if (fd < 0) {
        LOG("relais %s:%s injoignable\n", host, port);
        return -1;
    }
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    return fd;
}

static int send_all(int fd, const void *buffer, size_t length) {
    const char *p = buffer;
    while (length > 0) {
        ssize_t sent = send(fd, p, length, MSG_NOSIGNAL);
        if (sent <= 0) {
            return -1;
        }
        p += sent;
        length -= (size_t)sent;
    }
    return 0;
}

static int recv_all(int fd, void *buffer, size_t length) {
    char *p = buffer;
    while (length > 0) {
        ssize_t received = recv(fd, p, length, 0);
        if (received <= 0) {
            return -1;
        }
        p += received;
        length -= (size_t)received;
    }
    return 0;
}

/* Ouvre (une seule fois par processus) la connexion de controle et y attache la session. */
static int get_control_socket(void) {
    int fd = __atomic_load_n(&control_socket, __ATOMIC_ACQUIRE);
    if (fd >= 0) {
        return fd;
    }
    fd = connect_relay();
    if (fd < 0) {
        return -1;
    }
    int expected = -1;
    if (!__atomic_compare_exchange_n(&control_socket, &expected, fd, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
        close(fd); /* un autre fil d'execution l'a deja fait */
        return __atomic_load_n(&control_socket, __ATOMIC_ACQUIRE);
    }
    uint8_t head[13], reply[8];
    put64(head + 5, session);
    head[0] = OP_ATTACH;
    put32(head + 1, 8);
    if (send_all(fd, head, sizeof(head)) || recv_all(fd, reply, sizeof(reply))) {
        LOG("echec de l'attachement de la session au relais\n");
        close(fd);
        __atomic_store_n(&control_socket, -1, __ATOMIC_RELEASE);
        return -1;
    }
    LOG("session %016llx attachee au relais\n", (unsigned long long)session);
    return fd;
}

/* Envoie une requete (trame, en-tete et donnees d'un seul envoi) et lit la reponse.
   Renvoie le statut du relais ; *answer (a liberer) et sa taille, si demandes. */
static int send_request(int fd, uint8_t op, const uint8_t *header, uint32_t header_length,
                        const uint8_t *data, uint32_t data_length) {
    uint8_t frame[5];
    struct iovec parts[3];
    frame[0] = op;
    put32(frame + 1, header_length + data_length);
    parts[0].iov_base = frame;
    parts[0].iov_len = sizeof(frame);
    parts[1].iov_base = (void *)header;
    parts[1].iov_len = header_length;
    parts[2].iov_base = (void *)data;
    parts[2].iov_len = data_length;
    if (writev(fd, parts, data_length ? 3 : 2) != (ssize_t)(sizeof(frame) + header_length + data_length)) {
        return -1;
    }
    return 0;
}

static int receive_reply(int fd, uint8_t **answer, uint32_t *answer_length) {
    uint8_t reply[8];
    if (recv_all(fd, reply, sizeof(reply))) {
        return LIBUSB_ERROR_OTHER;
    }
    int status = (int32_t)get32(reply);
    uint32_t length = get32(reply + 4);
    uint8_t *payload = NULL;
    if (length > 0) {
        payload = malloc(length);
        if (!payload) {
            return LIBUSB_ERROR_NO_MEM;
        }
        if (recv_all(fd, payload, length)) {
            free(payload);
            return LIBUSB_ERROR_OTHER;
        }
    }
    if (answer) {
        *answer = payload;
    } else {
        free(payload);
    }
    if (answer_length) {
        *answer_length = length;
    }
    return status;
}

/* ---------------------------------------------------------------------------------------------- */
/* Ecritures acquittees d'avance                                                                   */
/* ---------------------------------------------------------------------------------------------- */
/*
 * Chaque aller-retour jusqu'au relais coute environ une milliseconde (le trajet Windows <-> conteneur), et une
 * inference en fait une vingtaine : ecritures et lectures en alternance stricte. Une lecture ne peut pas etre
 * anticipee, elle depend de la precedente ; une ecriture, si : le relais sert chaque connexion dans l'ordre, donc
 * une petite ecriture peut etre declaree faite des qu'elle est partie, sa reponse etant lue avant celle de
 * l'appel suivant. L'ordre sur le bus USB ne change pas ; une ecriture qui echoue est raportee a l'appel suivant.
 * Les grosses ecritures (le firmware, 256 Ko a la fois) restent synchrones, comme avant.
 */
#define EARLY_MAX 65536u   /* octets : au-dela, l'ecriture attend sa fin */
#define PENDING_MAX 64     /* ecritures acquittees d'avance en attente, par fil d'execution */

static int early_writes = 1; /* NCSD_EARLY=0 : toute ecriture attend sa fin, comme avant */

static __thread uint32_t pending_size[PENDING_MAX]; /* ce que chacune devait ecrire */
static __thread unsigned pending_writes, pending_head;
static __thread int pending_error;                  /* premiere erreur renconteree dans leurs reponses */

/* Lit les reponses des ecritures acquittees d'avance ; renvoie LIBUSB_ERROR_OTHER si la connexion est coupee. */
static int drain_writes(int fd) {
    while (pending_writes > 0) {
        uint8_t *body = NULL;
        uint32_t length = 0, expected = pending_size[pending_head];
        pending_head = (pending_head + 1) % PENDING_MAX;
        pending_writes--;
        int status = receive_reply(fd, &body, &length);
        if (status == LIBUSB_ERROR_OTHER || status == LIBUSB_ERROR_NO_MEM) {
            pending_writes = 0;
            free(body);
            return status;
        }
        uint32_t moved = length >= 4 ? get32(body) : 0; /* en ecriture, la reponse porte le compte d'octets */
        free(body);
        if (status < 0) {
            if (pending_error == LIBUSB_SUCCESS) {
                pending_error = status;
            }
        } else if (moved != expected && pending_error == LIBUSB_SUCCESS) {
            pending_error = LIBUSB_ERROR_IO;
            LOG("ecriture de %u octet(s) arretee a %u\n", expected, moved);
        }
    }
    int status = pending_error;
    pending_error = LIBUSB_SUCCESS;
    return status;
}

/* Envoie une requete (en-tete puis donnees eventuelles) et lit la reponse : d'abord celles des ecritures
   acquittees d'avance, puis la sienne. Renvoie le statut du relais ; *answer (a liberer) et sa taille, si demandes. */
static int exchange(int fd, uint8_t op, const uint8_t *header, uint32_t header_length,
                    const uint8_t *data, uint32_t data_length, uint8_t **answer, uint32_t *answer_length) {
    if (answer) {
        *answer = NULL;
    }
    if (answer_length) {
        *answer_length = 0;
    }
    if (send_request(fd, op, header, header_length, data, data_length)) {
        return LIBUSB_ERROR_OTHER;
    }
    int early = drain_writes(fd); /* apres l'envoi : la requete part sans attendre ces reponses */
    if (early == LIBUSB_ERROR_OTHER) {
        return early;
    }
    int status = receive_reply(fd, answer, answer_length);
    if (status == LIBUSB_ERROR_OTHER) {
        return status;
    }
    if (status == LIBUSB_SUCCESS && early != LIBUSB_SUCCESS) {
        status = early; /* une ecriture precedente a echoue : le flux n'est pas sur */
    }
    return status;
}

/* Requete sur la connexion du fil d'execution courant, rouverte au besoin.
   LIBUSB_ERROR_OTHER : le relais est injoignable ou la connexion a ete coupee. */
static int worker_socket_get(void) {
    if (__atomic_load_n(&control_socket, __ATOMIC_ACQUIRE) < 0 && get_control_socket() < 0) {
        return -1;
    }
    if (worker_socket < 0 && (worker_socket = connect_relay()) < 0) {
        return -1;
    }
    return worker_socket;
}

static void worker_socket_lost(void) {
    close(worker_socket);
    worker_socket = -1;
    pending_writes = 0;
    pending_error = LIBUSB_SUCCESS;
}

static int ask(uint8_t op, const uint8_t *header, uint32_t header_length,
               const uint8_t *data, uint32_t data_length, uint8_t **answer, uint32_t *answer_length) {
    int fd = worker_socket_get();
    if (fd < 0) {
        return LIBUSB_ERROR_OTHER;
    }
    int status = exchange(fd, op, header, header_length, data, data_length, answer, answer_length);
    if (status == LIBUSB_ERROR_OTHER) {
        worker_socket_lost();
    }
    return status;
}

/* Une petite ecriture, declaree faite des qu'elle est partie (voir plus haut) : LIBUSB_SUCCESS, ou une erreur. */
static int ask_early(uint8_t op, const uint8_t *header, uint32_t header_length, const uint8_t *data, uint32_t data_length) {
    int fd = worker_socket_get();
    if (fd < 0) {
        return LIBUSB_ERROR_OTHER;
    }
    if (send_request(fd, op, header, header_length, data, data_length)) {
        worker_socket_lost();
        return LIBUSB_ERROR_OTHER;
    }
    pending_size[(pending_head + pending_writes) % PENDING_MAX] = data_length;
    pending_writes++;
    return LIBUSB_SUCCESS;
}

/* En-tete commun : session, puis la poignee du peripherique. */
static uint8_t *handle_header(const libusb_device_handle *handle, uint8_t *p) {
    p = put64(p, session);
    return put32(p, handle->relay);
}

/* ---------------------------------------------------------------------------------------------- */
/* Peripheriques et descripteurs                                                                   */
/* ---------------------------------------------------------------------------------------------- */

static void free_device(libusb_device *device) {
    free(device->configuration);
    free(device);
}

/* Lit un champ de longueur donnee (u16 puis contenu) et en copie au plus `limit` octets. */
static int take(const uint8_t *body, uint32_t length, uint32_t *offset, uint8_t *target, uint32_t limit) {
    uint32_t p = *offset, size;
    if (p + 2 > length) {
        return -1;
    }
    size = get16(body + p);
    p += 2;
    if (p + size > length) {
        return -1;
    }
    memcpy(target, body + p, size < limit ? size : limit);
    *offset = p + size;
    return (int)size;
}

static libusb_device *parse_device(const uint8_t *body, uint32_t length, uint32_t *offset) {
    uint32_t p = *offset, size;
    if (p + 9 > length || body[p + 8] > 16) {
        return NULL;
    }
    libusb_device *device = calloc(1, sizeof(*device));
    if (!device) {
        return NULL;
    }
    device->references = 1;
    device->vendor = get16(body + p);
    device->product = get16(body + p + 2);
    device->release = get16(body + p + 4);
    device->port_count = body[p + 8] < MAX_PORTS ? body[p + 8] : MAX_PORTS;
    memcpy(device->ports, body + p + 9, device->port_count);
    p += 9 + body[p + 8];
    if (take(body, length, &p, (uint8_t *)device->instance, sizeof(device->instance) - 1) < 0 ||
        take(body, length, &p, device->descriptor, sizeof(device->descriptor)) < 0 || p + 2 > length) {
        goto broken;
    }
    size = get16(body + p);
    p += 2;
    if (p + size > length) {
        goto broken;
    }
    device->configuration = malloc(size ? size : 1);
    if (!device->configuration) {
        goto broken;
    }
    memcpy(device->configuration, body + p, size);
    device->configuration_length = (int)size;
    *offset = p + size;
    return device;
broken:
    free_device(device);
    return NULL;
}

/* Parcourt le descripteur de configuration brut. Sans cd : compte. Avec cd : remplit les
   structures libusb, allouees derriere lui dans le meme bloc (un seul free). */
static void walk_configuration(const libusb_device *device, struct libusb_config_descriptor *cd,
                               int *interfaces, int *endpoints) {
    const uint8_t *p = device->configuration, *end = p + device->configuration_length;
    struct libusb_interface *iface = cd ? (struct libusb_interface *)(cd + 1) : NULL;
    struct libusb_interface_descriptor *alt = cd ? (struct libusb_interface_descriptor *)(iface + cd->bNumInterfaces) : NULL;
    struct libusb_endpoint_descriptor *ep = cd ? (struct libusb_endpoint_descriptor *)(alt + cd->bNumInterfaces) : NULL;
    struct libusb_interface_descriptor *current = NULL;
    *interfaces = *endpoints = 0;
    while (p + 2 <= end && p[0] && p + p[0] <= end) {
        int size = p[0];
        if (p[1] == LIBUSB_DT_INTERFACE && size >= 9) {
            if (cd) {
                current = alt++;
                memcpy(current, p, 9);
                current->bNumEndpoints = 0;
                current->endpoint = ep;
                iface[*interfaces].altsetting = current;
                iface[*interfaces].num_altsetting = 1;
            }
            (*interfaces)++;
        } else if (p[1] == LIBUSB_DT_ENDPOINT && size >= 7 && (cd == NULL || current != NULL)) {
            if (cd) {
                memcpy(ep, p, 7);
                ep->wMaxPacketSize = get16(p + 4);
                current->bNumEndpoints++;
                ep++;
            }
            (*endpoints)++;
        }
        p += size;
    }
}

static int build_config(const libusb_device *device, struct libusb_config_descriptor **config) {
    int interfaces, endpoints;
    walk_configuration(device, NULL, &interfaces, &endpoints);
    if (interfaces == 0) {
        return LIBUSB_ERROR_INVALID_PARAM;
    }
    struct libusb_config_descriptor *cd = calloc(1, sizeof(*cd) + interfaces * (sizeof(struct libusb_interface) +
                        sizeof(struct libusb_interface_descriptor)) + endpoints * sizeof(struct libusb_endpoint_descriptor));
    if (!cd) {
        return LIBUSB_ERROR_NO_MEM;
    }
    cd->bLength = 9;
    cd->bDescriptorType = LIBUSB_DT_CONFIG;
    cd->wTotalLength = (uint16_t)device->configuration_length;
    cd->bNumInterfaces = (uint8_t)interfaces; // les interfaces et endpoints sont ranges derriere, dans cet ordre
    cd->bConfigurationValue = device->configuration[5];
    cd->iConfiguration = device->configuration[6];
    cd->bmAttributes = device->configuration[7];
    cd->MaxPower = device->configuration[8] * (get16(device->descriptor + 2) >= 0x0300 ? 8 : 2);
    cd->interface = (struct libusb_interface *)(cd + 1);
    walk_configuration(device, cd, &interfaces, &endpoints);
    *config = cd;
    return LIBUSB_SUCCESS;
}

static int config_descriptor(const libusb_device *device, struct libusb_config_descriptor **config) {
    if (!device || !config || device->configuration_length < 18) {
        return LIBUSB_ERROR_INVALID_PARAM;
    }
    return build_config(device, config);
}

/* ---------------------------------------------------------------------------------------------- */
/* Initialisation                                                                                  */
/* ---------------------------------------------------------------------------------------------- */

__attribute__((constructor)) static void gateway_load(void) {
    const char *debug = getenv("NCSD_DEBUG");
    logging = debug && *debug && strcmp(debug, "0") != 0;
    const char *early = getenv("NCSD_EARLY");
    early_writes = !(early && strcmp(early, "0") == 0);
    /* Un identifiant par processus : le relais en deduit qui possede quels peripheriques. */
    session = ((uint64_t)(uint32_t)getpid() << 32) ^ (uint64_t)time(NULL) ^ ((uint64_t)clock() << 15);
    session *= 0x9E3779B97F4A7C15ull;
    session |= 1;
}

int libusb_init(libusb_context **ctx) {
    if (ctx) {
        *ctx = calloc(1, sizeof(**ctx));
    }
    return LIBUSB_SUCCESS;
}

void libusb_exit(libusb_context *ctx) {
    free(ctx);
}

/* ---------------------------------------------------------------------------------------------- */
/* Liste, descripteurs, referencements                                                             */
/* ---------------------------------------------------------------------------------------------- */

ssize_t libusb_get_device_list(libusb_context *ctx, libusb_device ***list) {
    (void)ctx;
    if (!list) {
        return LIBUSB_ERROR_INVALID_PARAM;
    }
    uint8_t header[8], *body = NULL;
    uint32_t length = 0;
    put64(header, session);
    int status = ask(OP_LIST, header, sizeof(header), NULL, 0, &body, &length);
    if (status < 0) {
        LOG("liste impossible : %d\n", status);
        return status;
    }
    uint32_t count = length >= 4 ? get32(body) : 0, offset = 4, filled = 0;
    // libusb termine la liste par un element nul : les appelants bouclent jusqu'a lui.
    libusb_device **devices = calloc(count + 1, sizeof(*devices));
    if (!devices) {
        free(body);
        return LIBUSB_ERROR_NO_MEM;
    }
    for (uint32_t i = 0; i < count; i++) {
        libusb_device *device = parse_device(body, length, &offset);
        if (!device) {
            break;
        }
        devices[filled++] = device;
    }
    free(body);
    LOG("%u peripherique(s) vu(s) par le relais\n", filled);
    for (uint32_t i = 0; i < filled; i++) {
        LOG("  %04x:%04x instance %s\n", devices[i]->vendor, devices[i]->product, devices[i]->instance);
    }
    *list = devices;
    return (ssize_t)filled;
}

void libusb_free_device_list(libusb_device **list, int unref_devices) {
    if (!list) {
        return;
    }
    if (unref_devices) {
        for (libusb_device **p = list; *p; p++) {
            libusb_unref_device(*p);
        }
    }
    free(list);
}

libusb_device *libusb_ref_device(libusb_device *device) {
    if (device) {
        __atomic_add_fetch(&device->references, 1, __ATOMIC_RELAXED);
    }
    return device;
}

void libusb_unref_device(libusb_device *device) {
    if (device && __atomic_sub_fetch(&device->references, 1, __ATOMIC_ACQ_REL) == 0) {
        free_device(device);
    }
}

int libusb_get_device_descriptor(libusb_device *device, struct libusb_device_descriptor *descriptor) {
    if (!device || !descriptor) {
        return LIBUSB_ERROR_INVALID_PARAM;
    }
    memset(descriptor, 0, sizeof(*descriptor));
    memcpy(descriptor, device->descriptor, sizeof(device->descriptor));
    LOG("descripteur de %04x:%04x demande\n", descriptor->idVendor, descriptor->idProduct);
    return LIBUSB_SUCCESS;
}

int libusb_get_config_descriptor(libusb_device *device, uint8_t config_index,
                                 struct libusb_config_descriptor **config) {
    return !device || config_index != 0 ? LIBUSB_ERROR_NOT_FOUND : config_descriptor(device, config);
}

int libusb_get_active_config_descriptor(libusb_device *device, struct libusb_config_descriptor **config) {
    return config_descriptor(device, config);
}

int libusb_get_config_descriptor_by_value(libusb_device *device, uint8_t bConfigurationValue,
                                          struct libusb_config_descriptor **config) {
    if (!device || device->configuration_length < 6 || bConfigurationValue != device->configuration[5]) {
        return LIBUSB_ERROR_NOT_FOUND;
    }
    return config_descriptor(device, config);
}

void libusb_free_config_descriptor(struct libusb_config_descriptor *config) {
    free(config); /* interfaces et endpoints sont dans le meme bloc */
}

int libusb_get_port_numbers(libusb_device *device, uint8_t *port_numbers, int port_numbers_len) {
    if (!device || !port_numbers || port_numbers_len <= 0) {
        return LIBUSB_ERROR_INVALID_PARAM;
    }
    if (device->port_count > port_numbers_len) {
        return LIBUSB_ERROR_OVERFLOW;
    }
    memcpy(port_numbers, device->ports, device->port_count);
    LOG("%u numero(s) de port demande(s) pour %04x:%04x -> %u\n", device->port_count, device->vendor,
        device->product, device->ports[0]);
    return device->port_count;
}

/* Le relais signale toutes les cles sur le bus 1, port 1 : le pilote construit avec ce
   numero le nom de la cle et exige de le retrouver identique avant et apres demarrage. */
uint8_t libusb_get_bus_number(libusb_device *device) {
    (void)device;
    return 1;
}

uint8_t libusb_get_device_address(libusb_device *device) {
    return device ? (uint8_t)(device->product == 0x2485 ? 2 : device->product == 0x2150 ? 1 : 3) : 0;
}

int libusb_get_max_packet_size(libusb_device *device, unsigned char endpoint) {
    struct libusb_config_descriptor *cd = NULL;
    int status = config_descriptor(device, &cd);
    if (status < 0) {
        return status;
    }
    int size = LIBUSB_ERROR_NOT_FOUND;
    for (int i = 0; i < cd->bNumInterfaces && size == LIBUSB_ERROR_NOT_FOUND; i++) {
        const struct libusb_interface_descriptor *alt = cd->interface[i].altsetting;
        for (int e = 0; e < alt->bNumEndpoints; e++) {
            if (alt->endpoint[e].bEndpointAddress == endpoint) {
                size = alt->endpoint[e].wMaxPacketSize;
                break;
            }
        }
    }
    free(cd);
    return size;
}

libusb_device *libusb_get_device(libusb_device_handle *handle) {
    return handle ? handle->device : NULL;
}

/* ---------------------------------------------------------------------------------------------- */
/* Ouverture et fermeture                                                                          */
/* ---------------------------------------------------------------------------------------------- */

int libusb_open(libusb_device *device, libusb_device_handle **handle) {
    if (!device || !handle) {
        return LIBUSB_ERROR_INVALID_PARAM;
    }
    uint32_t length = (uint32_t)strlen(device->instance);
    uint8_t header[14], *answer = NULL, *p = put64(header, session);
    uint32_t answer_length = 0;
    p = put16(p, device->vendor);
    p = put16(p, device->product);
    put16(p, (uint16_t)length);
    int status = ask(OP_OPEN, header, sizeof(header), (const uint8_t *)device->instance, length, &answer, &answer_length);
    if (status < 0) {
        LOG("ouverture de %s refusee : %d\n", device->instance, status);
        return status == LIBUSB_ERROR_OTHER ? LIBUSB_ERROR_IO : status;
    }
    libusb_device_handle *opened = calloc(1, sizeof(*opened));
    if (!opened || answer_length < 4) {
        free(opened);
        free(answer);
        return LIBUSB_ERROR_NO_MEM;
    }
    opened->relay = get32(answer);
    opened->device = libusb_ref_device(device);
    free(answer);
    LOG("%s ouverte (poignee %u)\n", device->instance, opened->relay);
    *handle = opened;
    return LIBUSB_SUCCESS;
}

void libusb_close(libusb_device_handle *handle) {
    if (!handle) {
        return;
    }
    uint8_t header[12];
    ask(OP_CLOSE, handle_header(handle, header), sizeof(header), NULL, 0, NULL, NULL);
    LOG("poignee %u fermee\n", handle->relay);
    libusb_unref_device(handle->device);
    free(handle);
}

libusb_device_handle *libusb_open_device_with_vid_pid(libusb_context *ctx, uint16_t vendor, uint16_t product) {
    libusb_device **list = NULL;
    libusb_device_handle *handle = NULL;
    ssize_t count = libusb_get_device_list(ctx, &list);
    for (ssize_t i = 0; i < count && !handle; i++) {
        struct libusb_device_descriptor descriptor;
        if (libusb_get_device_descriptor(list[i], &descriptor) == LIBUSB_SUCCESS &&
            descriptor.idVendor == vendor && descriptor.idProduct == product) {
            if (libusb_open(list[i], &handle) != LIBUSB_SUCCESS) {
                handle = NULL;
            }
        }
    }
    libusb_free_device_list(list, 1);
    return handle;
}

int libusb_get_configuration(libusb_device_handle *handle, int *config) {
    if (!handle || !config) {
        return LIBUSB_ERROR_INVALID_PARAM;
    }
    *config = 1;
    return LIBUSB_SUCCESS;
}

/* Configuration, appartenance de l'interface et pilote noyau : gere par Windows, rien a faire. */
int libusb_set_configuration(libusb_device_handle *handle, int config) {
    (void)handle;
    (void)config;
    return LIBUSB_SUCCESS;
}

int libusb_claim_interface(libusb_device_handle *handle, int interface_number) {
    (void)handle;
    (void)interface_number;
    return LIBUSB_SUCCESS;
}

int libusb_release_interface(libusb_device_handle *handle, int interface_number) {
    (void)handle;
    (void)interface_number;
    return LIBUSB_SUCCESS;
}

int libusb_set_interface_alt_setting(libusb_device_handle *handle, int interface_number, int alternate_setting) {
    (void)handle;
    (void)interface_number;
    (void)alternate_setting;
    return LIBUSB_SUCCESS;
}

int libusb_detach_kernel_driver(libusb_device_handle *handle, int interface_number) {
    (void)handle;
    (void)interface_number;
    return LIBUSB_SUCCESS;
}

int libusb_attach_kernel_driver(libusb_device_handle *handle, int interface_number) {
    (void)handle;
    (void)interface_number;
    return LIBUSB_SUCCESS;
}

int libusb_kernel_driver_active(libusb_device_handle *handle, int interface_number) {
    (void)handle;
    (void)interface_number;
    return 0;
}

int libusb_set_auto_detach_kernel_driver(libusb_device_handle *handle, int enable) {
    (void)handle;
    (void)enable;
    return LIBUSB_SUCCESS;
}

int libusb_reset_device(libusb_device_handle *handle) {
    (void)handle;
    return LIBUSB_ERROR_NOT_SUPPORTED;
}

int libusb_clear_halt(libusb_device_handle *handle, unsigned char endpoint) {
    if (!handle) {
        return LIBUSB_ERROR_INVALID_PARAM;
    }
    uint8_t header[13], *p = handle_header(handle, header);
    *p = endpoint;
    ask(OP_ABORT, header, sizeof(header), NULL, 0, NULL, NULL);
    return LIBUSB_SUCCESS;
}

/* ---------------------------------------------------------------------------------------------- */
/* Transferts                                                                                      */
/* ---------------------------------------------------------------------------------------------- */

int libusb_bulk_transfer(libusb_device_handle *handle, unsigned char endpoint, unsigned char *data,
                         int length, int *transferred, unsigned int timeout) {
    if (!handle || !data || length < 0 || !transferred) {
        return LIBUSB_ERROR_INVALID_PARAM;
    }
    int incoming = endpoint & LIBUSB_ENDPOINT_IN, total = 0;
    while (total < length) {
        uint32_t chunk = (uint32_t)(length - total);
        if (chunk > CHUNK) {
            chunk = CHUNK;
        }
        LOG("transfert %s endpoint 0x%02x, %u octet(s)\n", incoming ? "entree" : "sortie", endpoint, chunk);
        uint8_t header[21], *answer = NULL, *p = handle_header(handle, header);
        uint32_t answer_length = 0;
        *p++ = endpoint;
        p = put32(p, timeout ? timeout : NO_TIMEOUT);
        put32(p, chunk);
        int status;
        if (!incoming && early_writes && chunk <= EARLY_MAX && pending_writes < PENDING_MAX) {
            /* petite ecriture : declaree faite des qu'elle est partie (voir « Ecritures acquittees d'avance ») */
            status = ask_early(OP_BULK_OUT, header, sizeof(header), data + total, chunk);
            if (status < 0) {
                *transferred = total;
                return status == LIBUSB_ERROR_OTHER ? LIBUSB_ERROR_IO : status;
            }
            total += (int)chunk;
            continue;
        }
        status = ask(incoming ? OP_BULK_IN : OP_BULK_OUT, header, sizeof(header), incoming ? NULL : data + total,
                     incoming ? 0 : chunk, &answer, &answer_length);
        if (status < 0) {
            *transferred = total; /* libusb : en cas de delai depasse, ce qui est arrive reste compte */
            free(answer);
            return status == LIBUSB_ERROR_OTHER ? LIBUSB_ERROR_IO : status;
        }
        uint32_t moved = answer_length >= 4 ? get32(answer) : 0;
        /* En lecture, la reponse transporte les donnees derriere le compte ; en ecriture, le compte seul. */
        if (moved > chunk || (incoming && answer_length < 4 + moved)) {
            moved = 0;
        }
        if (incoming) {
            memcpy(data + total, answer + 4, moved);
        }
        free(answer);
        total += (int)moved;
        if (moved < chunk) {
            break; /* entree : paquet court, la lecture est terminee ; sortie : arret anormal */
        }
    }
    *transferred = total;
    return LIBUSB_SUCCESS;
}

/* Le relais ne sert que GET_DESCRIPTOR : c'est la seule requete de controle du pilote. */
int libusb_control_transfer(libusb_device_handle *handle, uint8_t request_type, uint8_t bRequest,
                            uint16_t wValue, uint16_t wIndex, unsigned char *data, uint16_t wLength,
                            unsigned int timeout) {
    (void)timeout; /* le relais applique son propre delai aux requetes de controle */
    if (!handle || (!data && wLength)) {
        return LIBUSB_ERROR_INVALID_PARAM;
    }
    uint8_t header[20], *answer = NULL, *p = handle_header(handle, header);
    uint32_t answer_length = 0;
    *p++ = request_type;
    *p++ = bRequest;
    p = put16(p, wValue);
    p = put16(p, wIndex);
    put16(p, wLength);
    int status = ask(OP_CONTROL, header, sizeof(header), NULL, 0, &answer, &answer_length);
    if (status < 0) {
        free(answer);
        return status;
    }
    uint32_t moved = answer_length >= 2 ? get16(answer) : 0;
    if (moved > wLength || answer_length < 2 + moved) {
        moved = 0;
    }
    if (moved) {
        memcpy(data, answer + 2, moved);
    }
    free(answer);
    return (int)moved;
}

int libusb_get_string_descriptor_ascii(libusb_device_handle *handle, uint8_t desc_index, unsigned char *data,
                                       int length) {
    if (!handle || !data || length < 1) {
        return LIBUSB_ERROR_INVALID_PARAM;
    }
    unsigned char wide[256];
    int size = libusb_control_transfer(handle, LIBUSB_ENDPOINT_IN, LIBUSB_REQUEST_GET_DESCRIPTOR,
                                       (uint16_t)((LIBUSB_DT_STRING << 8) | desc_index), 0x0409, wide,
                                       sizeof(wide), 1000);
    if (size < 2) {
        return size < 0 ? size : LIBUSB_ERROR_PIPE;
    }
    int count = 0;
    for (int i = 2; i + 1 < size && count < length - 1; i += 2) {
        data[count++] = wide[i] < 0x80 ? wide[i] : '?';
    }
    data[count] = 0;
    return count + 1;
}

/* ---------------------------------------------------------------------------------------------- */
/* Divers                                                                                          */
/* ---------------------------------------------------------------------------------------------- */

int libusb_has_capability(uint32_t capability) {
    (void)capability;
    return 0;
}

const struct libusb_version *libusb_get_version(void) {
    static const struct libusb_version version = {1, 0, 22, 0, "", "passerelle ncs1"};
    return &version;
}

void libusb_set_debug(libusb_context *ctx, int level) {
    (void)ctx;
    logging = level > 2;
}

int libusb_handle_events(libusb_context *ctx) {
    (void)ctx;
    return LIBUSB_SUCCESS;
}

int libusb_handle_events_completed(libusb_context *ctx, int *completed) {
    (void)ctx;
    (void)completed;
    return LIBUSB_SUCCESS;
}

int libusb_handle_events_timeout(libusb_context *ctx, struct timeval *tv) {
    (void)ctx;
    (void)tv;
    return LIBUSB_SUCCESS;
}

int libusb_handle_events_timeout_completed(libusb_context *ctx, struct timeval *tv, int *completed) {
    (void)ctx;
    (void)tv;
    (void)completed;
    return LIBUSB_SUCCESS;
}

int libusb_get_next_timeout(libusb_context *ctx, struct timeval *tv) {
    (void)ctx;
    (void)tv;
    return 0;
}

static const char *const error_names[] = {
    "LIBUSB_ERROR_IO", "LIBUSB_ERROR_INVALID_PARAM", "LIBUSB_ERROR_ACCESS", "LIBUSB_ERROR_NO_DEVICE",
    "LIBUSB_ERROR_NOT_FOUND", "LIBUSB_ERROR_BUSY", "LIBUSB_ERROR_TIMEOUT", "LIBUSB_ERROR_OVERFLOW",
    "LIBUSB_ERROR_PIPE", "LIBUSB_ERROR_INTERRUPTED", "LIBUSB_ERROR_NO_MEM", "LIBUSB_ERROR_NOT_SUPPORTED"};

const char *libusb_error_name(int code) {
    if (code == LIBUSB_SUCCESS) {
        return "LIBUSB_SUCCESS";
    }
    if (code == LIBUSB_ERROR_OTHER) {
        return "LIBUSB_ERROR_OTHER";
    }
    return code <= LIBUSB_ERROR_IO && code >= LIBUSB_ERROR_NOT_SUPPORTED
               ? error_names[-code - 1] : "LIBUSB_ERROR inconnu";
}

const char *libusb_strerror(enum libusb_error code) {
    switch (code) {
        case LIBUSB_SUCCESS: return "Success";
        case LIBUSB_ERROR_IO: return "Input/output error";
        case LIBUSB_ERROR_INVALID_PARAM: return "Invalid parameter";
        case LIBUSB_ERROR_ACCESS: return "Access denied (insufficient permissions)";
        case LIBUSB_ERROR_NO_DEVICE: return "No such device (it may have been disconnected)";
        case LIBUSB_ERROR_NOT_FOUND: return "Entity not found";
        case LIBUSB_ERROR_BUSY: return "Resource busy";
        case LIBUSB_ERROR_TIMEOUT: return "Operation timed out";
        case LIBUSB_ERROR_OVERFLOW: return "Overflow";
        case LIBUSB_ERROR_PIPE: return "Pipe error";
        case LIBUSB_ERROR_INTERRUPTED: return "System call interrupted (perhaps due to signal)";
        case LIBUSB_ERROR_NO_MEM: return "Insufficient memory";
        case LIBUSB_ERROR_NOT_SUPPORTED: return "Operation not supported or unimplemented on this platform";
        case LIBUSB_ERROR_OTHER: return "Unknown error";
        default: return "Unknown error";
    }
}
