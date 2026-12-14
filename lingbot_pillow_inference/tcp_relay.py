"""Forward robot HTTP connections to a loopback model service, without decoding."""
import argparse
import ipaddress
import socket
import socketserver
import threading


def make_relay(address, target, allowed_clients, idle_timeout=120):
    allowed = {str(ipaddress.IPv4Address(value)) for value in allowed_clients}
    if not allowed:
        raise ValueError('At least one allowed client IP is required')

    class Handler(socketserver.BaseRequestHandler):
        def handle(self):
            try:
                upstream = socket.create_connection(target, timeout=5)
            except OSError as exc:
                print(f'Relay target unavailable: {exc}', flush=True)
                return
            with upstream:
                self.request.settimeout(idle_timeout)
                upstream.settimeout(idle_timeout)

                def copy(source, destination):
                    try:
                        while True:
                            data = source.recv(65536)
                            if not data:
                                break
                            destination.sendall(data)
                    except OSError:
                        pass
                    finally:
                        try:
                            destination.shutdown(socket.SHUT_WR)
                        except OSError:
                            pass

                response = threading.Thread(target=copy, args=(upstream, self.request), daemon=True)
                response.start()
                copy(self.request, upstream)
                response.join(timeout=idle_timeout + 1)

    class Relay(socketserver.ThreadingTCPServer):
        allow_reuse_address = True
        daemon_threads = True

        def verify_request(self, request, client_address):
            if client_address[0] in allowed:
                return True
            print(f'Rejected relay client {client_address[0]}', flush=True)
            return False

    return Relay(address, Handler)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bind', default='192.168.2.54', type=ipaddress.IPv4Address)
    parser.add_argument('--port', default=18001, type=int)
    parser.add_argument('--target-port', default=8000, type=int)
    parser.add_argument('--allow-client', action='append', required=True, type=ipaddress.IPv4Address)
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535 or not 1 <= args.target_port <= 65535:
        parser.error('Ports must be in 1..65535')
    with make_relay((str(args.bind), args.port), ('127.0.0.1', args.target_port), args.allow_client) as server:
        print(f'ALOHA RELAY READY {args.bind}:{server.server_address[1]} -> '
              f'127.0.0.1:{args.target_port}; allowed clients: '
              + ', '.join(str(ip) for ip in args.allow_client), flush=True)
        try:
            server.serve_forever(poll_interval=0.2)
        except KeyboardInterrupt:
            return 0
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
