package instance_test

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	natsjwt "github.com/nats-io/jwt/v2"
	"github.com/nats-io/nats-server/v2/server"
	"github.com/nats-io/nats.go"
	"github.com/nats-io/nkeys"

	"github.com/impire-io/soulstream-inference/adapter/standin"
	"github.com/impire-io/soulstream-inference/client"
	"github.com/impire-io/soulstream-inference/instance"
)

// The agent-scope publish template, as a test fixture. The canonical
// source is soulstream-identity's exported AgentScope* (the cycle guard
// keeps this repo from importing the identity plane); the product's
// consumer-position e2e is the drift court, exactly as with workloads'
// dual-written tag keys. What matters here is the measured composition:
// an inference capability is a TOOL, and reachability rides the shipped
// `{{tag(tool)}}` machinery with zero scope widening.
var agentScopePub = []string{
	"SOULSTREAM.TOPICS.OPS.{{tag(topic)}}",
	"SOULSTREAM.PERSONA.NOTIFY.*",
	"SOULSTREAM.SVC.{{tag(tool)}}",
	"_INBOX.>",
	"$JS.API.INFO",
}

var agentScopeSub = []string{
	"SOULSTREAM.TOPICS.OPS.{{tag(topic)}}",
	"SOULSTREAM.TOPICS.INFO.>",
	"SOULSTREAM.PERSONA.NOTIFY.{{name()}}",
	"_INBOX.>",
}

// Acceptance criterion 1's scope arm (design 0001 §8.1): on a real
// operator-mode server with the agent scope installed as a scoped signer,
// a mint tagged with the capability's tool name reaches anycast, and a
// tag-less mint is denied by the server — the template is the whole
// policy.
func TestAgentScopeReachesTheCapability(t *testing.T) {
	opKP, _ := nkeys.CreateOperator()
	opPub, _ := opKP.PublicKey()
	sysKP, _ := nkeys.CreateAccount()
	sysPub, _ := sysKP.PublicKey()
	accKP, _ := nkeys.CreateAccount()
	accPub, _ := accKP.PublicKey()
	scopeKP, _ := nkeys.CreateAccount()
	scopePub, _ := scopeKP.PublicKey()

	oc := natsjwt.NewOperatorClaims(opPub)
	oc.Name = "infer-scope-op"
	opJWT, err := oc.Encode(opKP)
	if err != nil {
		t.Fatal(err)
	}
	sc := natsjwt.NewAccountClaims(sysPub)
	sc.Name = "SYS"
	sysJWT, err := sc.Encode(opKP)
	if err != nil {
		t.Fatal(err)
	}
	ac := natsjwt.NewAccountClaims(accPub)
	ac.Name = "infer-scope-app"
	scope := natsjwt.NewUserScope()
	scope.Key = scopePub
	scope.Role = "soulstream-agent"
	scope.Template = natsjwt.UserPermissionLimits{
		Permissions: natsjwt.Permissions{
			Pub: natsjwt.Permission{Allow: natsjwt.StringList(agentScopePub)},
			Sub: natsjwt.Permission{Allow: natsjwt.StringList(agentScopeSub)},
		},
	}
	ac.SigningKeys.AddScopedSigner(scope)
	accJWT, err := ac.Encode(opKP)
	if err != nil {
		t.Fatal(err)
	}

	cfg := fmt.Sprintf(`
listen: 127.0.0.1:-1
operator: %s
system_account: %s
resolver: MEMORY
resolver_preload: {
  %s: %s,
  %s: %s,
}
`, opJWT, sysPub, sysPub, sysJWT, accPub, accJWT)
	cfgPath := filepath.Join(t.TempDir(), "server.conf")
	if err := os.WriteFile(cfgPath, []byte(cfg), 0o600); err != nil {
		t.Fatal(err)
	}
	opts, err := server.ProcessConfigFile(cfgPath)
	if err != nil {
		t.Fatal(err)
	}
	opts.NoLog, opts.NoSigs = true, true
	srv, err := server.NewServer(opts)
	if err != nil {
		t.Fatal(err)
	}
	go srv.Start()
	t.Cleanup(srv.Shutdown)
	if !srv.ReadyForConnections(10 * time.Second) {
		t.Fatal("server not ready")
	}

	// The instance runs as infrastructure: an account-signed unrestricted
	// user, the deployment's own standing.
	issue := func(name string, tags []string, scoped bool) string {
		t.Helper()
		ukp, _ := nkeys.CreateUser()
		uPub, _ := ukp.PublicKey()
		uc := natsjwt.NewUserClaims(uPub)
		uc.Name = name
		uc.IssuerAccount = accPub
		for _, tag := range tags {
			uc.Tags.Add(tag)
		}
		var token string
		var err error
		if scoped {
			// A scoped-signer user carries no permissions of its own — the
			// server clamps it to the signer's template.
			uc.SetScoped(true)
			token, err = uc.Encode(scopeKP)
		} else {
			token, err = uc.Encode(accKP)
		}
		if err != nil {
			t.Fatal(err)
		}
		seed, _ := ukp.Seed()
		creds, err := natsjwt.FormatUserConfig(token, seed)
		if err != nil {
			t.Fatal(err)
		}
		path := filepath.Join(t.TempDir(), name+".creds")
		if err := os.WriteFile(path, creds, 0o600); err != nil {
			t.Fatal(err)
		}
		return path
	}

	ncInstance, err := nats.Connect(srv.ClientURL(), nats.UserCredentials(issue("instance", nil, false)))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(ncInstance.Close)
	in, err := instance.Serve(ncInstance, instance.Config{Capability: "chat"}, standin.New("scoped"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = in.Stop() })

	// The granted arm: the capability's tool tag, nothing else new.
	granted, err := nats.Connect(srv.ClientURL(),
		nats.UserCredentials(issue("clerk", []string{"persona:clerk", "tool:infer-chat"}, true)))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(granted.Close)
	res, err := client.Collect(granted, client.AnycastSubject("chat"), []byte("hello"), false, 3*time.Second)
	if err != nil {
		t.Fatalf("granted agent could not think: %v", err)
	}
	if !strings.Contains(res.Text, "model=scoped") {
		t.Fatalf("granted agent's answer: %q", res.Text)
	}

	// The refused arm: no tool tag, the publish dies at the server.
	violations := make(chan error, 4)
	ungranted, err := nats.Connect(srv.ClientURL(),
		nats.UserCredentials(issue("clerk2", []string{"persona:clerk2"}, true)),
		nats.ErrorHandler(func(_ *nats.Conn, _ *nats.Subscription, e error) { violations <- e }))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(ungranted.Close)
	if err := ungranted.PublishRequest(client.AnycastSubject("chat"), "_INBOX.probe", []byte("hello")); err != nil {
		t.Fatal(err)
	}
	if err := ungranted.Flush(); err != nil {
		t.Fatal(err)
	}
	select {
	case e := <-violations:
		if !strings.Contains(strings.ToLower(e.Error()), "permission") {
			t.Fatalf("want a permissions violation, got %v", e)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("the tag-less agent was NOT denied by the server")
	}
}
