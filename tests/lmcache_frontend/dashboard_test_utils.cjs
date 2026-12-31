// SPDX-License-Identifier: Apache-2.0
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const staticDir = path.join(__dirname, '../../lmcache/lmcache_frontend/static');
const source = fs.readFileSync(path.join(staticDir, 'js/app.js'), 'utf8');

function dashboard(respond = () => new Response('{}')) {
    const elements = new Map();
    const requests = [];
    const alerts = [];
    function buttons() {
        const result = [];
        function visit(node) {
            for (const child of node.children) {
                if (child.className?.split(' ').some(name => ['edit-node', 'delete-node'].includes(name))) {
                    child.kind = child.className.includes('edit-node') ? 'edit-node' : 'delete-node';
                    result.push(child);
                }
                visit(child);
            }
        }
        for (const node of elements.values()) visit(node);
        return result;
    }
    function element() {
        return {
            value: '', dataset: {}, checked: false, disabled: false,
            textContent: '', children: [], listeners: {},
            get innerHTML() { return this.html || ''; },
            set innerHTML(value) { this.html = value; this.children = []; },
            classList: {add() {}, remove() {}},
            addEventListener(event, callback) { this.listeners[event] = callback; },
            appendChild(child) {
                this.children.push(child);
                if (child.nodeType === 3) {
                    this.html = (this.html || '') + child.textContent
                        .replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;');
                    return;
                }
            },
        };
    }
    const document = {
        getElementById(id) {
            if (!elements.has(id)) elements.set(id, element());
            return elements.get(id);
        },
        createElement: element,
        createTextNode: text => ({nodeType: 3, textContent: String(text)}),
        addEventListener() {},
        querySelector() { return {id: 'metrics'}; },
        querySelectorAll(selector) {
            return buttons().filter(button => selector === `.${button.kind}`);
        },
    };
    const window = {
        location: new URL('http://frontend.test/'),
        addEventListener(event, callback) { this[event] = callback; },
        fetch: async (resource, options = {}) => {
            requests.push({url: resource, ...options});
            return respond(resource, options);
        },
    };
    const context = vm.createContext({
        document, window, URL, Request, Headers, console,
        sessionStorage: {getItem: () => null},
        fetch: (...args) => window.fetch(...args),
        alert: message => alerts.push(message), confirm: () => true,
    });
    vm.runInContext(source, context);
    return {
        document, requests, alerts, get buttons() { return buttons(); }, context, window,
        run: code => vm.runInContext(code, context),
        field: (id, value) => { document.getElementById(id).value = value; },
    };
}


module.exports = {dashboard, staticDir};
