// soulstream-inference — the mind's binary: run one instance (one model
// behind one adapter), or run the door harnesses think through.
package main

import (
	"context"
	"flag"
	"fmt"
	"net/http"
	"os"
	"os/signal"
	"syscall"
	"time"

	"github.com/nats-io/nats.go"

	"github.com/impire-io/soulstream-inference/adapter/anthropic"
	"github.com/impire-io/soulstream-inference/adapter/openai"
	"github.com/impire-io/soulstream-inference/adapter/standin"
	"github.com/impire-io/soulstream-inference/door"
	"github.com/impire-io/soulstream-inference/instance"
	"github.com/impire-io/soulstream-inference/internal/version"
)

func main() {
	if len(os.Args) < 2 {
		usage()
		os.Exit(2)
	}
	var err error
	switch os.Args[1] {
	case "serve":
		err = cmdServe(os.Args[2:])
	case "door":
		err = cmdDoor(os.Args[2:])
	case "version":
		fmt.Println(version.Version)
	default:
		usage()
		os.Exit(2)
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, "soulstream-inference:", err)
		os.Exit(1)
	}
}

func usage() {
	fmt.Fprintln(os.Stderr, `soulstream-inference — the realm serves its agents' thinking

Usage:
  soulstream-inference serve --nats URL [--adapter standin|anthropic|openai] [--model NAME]
                             [--base-url URL] [--api-key-env VAR] [--capability chat] [--tags k:v,...]
                                              run one instance — one model behind one adapter
  soulstream-inference door  --nats URL --listen ADDR --key KEY
                                              run the door harnesses think through
  soulstream-inference version`)
}

func cmdServe(args []string) error {
	fs := flag.NewFlagSet("serve", flag.ExitOnError)
	natsURL := fs.String("nats", nats.DefaultURL, "NATS URL")
	adapterName := fs.String("adapter", "standin", "standin | anthropic | openai")
	model := fs.String("model", "", "the model this instance wraps (required for real adapters)")
	baseURL := fs.String("base-url", "", "provider endpoint override (an explicit URL makes openai keyless-legal — a local runtime)")
	keyEnv := fs.String("api-key-env", "", "environment variable holding the provider key (default per adapter: ANTHROPIC_API_KEY / OPENAI_API_KEY)")
	capability := fs.String("capability", "chat", "the capability pool this instance serves")
	tags := fs.String("tags", "", "instance tags, k:v comma-separated")
	_ = fs.Parse(args)

	// The custody line at the binary's scale: the deployment hands the key
	// to the process's environment and names the variable; the adapter
	// still sees construction-time config only.
	readKey := func(def string) string {
		name := *keyEnv
		if name == "" {
			name = def
		}
		return os.Getenv(name)
	}
	var ad instance.Adapter
	var err error
	switch *adapterName {
	case "standin":
		m := *model
		if m == "" {
			m = "standin"
		}
		ad = standin.New(m)
	case "anthropic":
		ad, err = anthropic.New(anthropic.Config{
			APIKey: readKey("ANTHROPIC_API_KEY"), BaseURL: *baseURL, Model: *model,
		})
	case "openai":
		ad, err = openai.New(openai.Config{
			APIKey: readKey("OPENAI_API_KEY"), BaseURL: *baseURL, Model: *model,
		})
	default:
		return fmt.Errorf("serve: unknown adapter %q — standin, anthropic or openai", *adapterName)
	}
	if err != nil {
		return err
	}

	nc, err := nats.Connect(*natsURL)
	if err != nil {
		return err
	}
	defer nc.Close()
	in, err := instance.Serve(nc, instance.Config{
		Capability: *capability, Tags: *tags, Formats: "text/plain,application/json",
	}, ad)
	if err != nil {
		return err
	}
	fmt.Printf("instance %s serving %s as model %q (%s)\n", in.ID(), *capability, ad.Model(), *adapterName)
	waitForSignal()
	return in.Stop()
}

func cmdDoor(args []string) error {
	fs := flag.NewFlagSet("door", flag.ExitOnError)
	natsURL := fs.String("nats", nats.DefaultURL, "NATS URL")
	listen := fs.String("listen", "127.0.0.1:8600", "HTTP listen address")
	key := fs.String("key", "", "the realm key the door accepts (required)")
	_ = fs.Parse(args)
	if *key == "" {
		return fmt.Errorf("door: --key is required — an open door is refused, not defaulted")
	}

	nc, err := nats.Connect(*natsURL)
	if err != nil {
		return err
	}
	defer nc.Close()
	d := &door.Door{Conn: nc, Authorize: func(k string) bool { return k == *key }}
	h, err := d.Handler()
	if err != nil {
		return err
	}
	srv := &http.Server{Addr: *listen, Handler: h, ReadHeaderTimeout: 10 * time.Second}
	go func() {
		waitForSignal()
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		_ = srv.Shutdown(ctx)
	}()
	fmt.Printf("door listening on %s\n", *listen)
	if err := srv.ListenAndServe(); err != nil && err != http.ErrServerClosed {
		return err
	}
	return nil
}

func waitForSignal() {
	ch := make(chan os.Signal, 1)
	signal.Notify(ch, syscall.SIGINT, syscall.SIGTERM)
	<-ch
}
